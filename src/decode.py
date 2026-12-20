"""Greedy & Beam Search decoding for BOTH models (Section 8 — Member 3, Notes 6 & 7).

Both models expose the same contract (see LAB3_SECTIONING §3):
    Transformer: memory, src_mask = model.encode(src)
                 logits, cross    = model.decode_step(prefix (n,t), memory, src_mask, return_attentions=True)
    RNN:         enc_out, state, mask = model.encode(src, src_lengths)
                 logits, state, attn  = model.decode_step(prev_token (n,), state, enc_out, mask)
A tiny "stepper" adapter hides the difference, so ONE greedy and ONE beam-search
implementation serve both architectures.

Beam search (from scratch)
--------------------------
* Hypothesis score = sum of token log-probabilities.
* Every step, all active hypotheses are expanded over the whole vocabulary and the
  `beam_size` best (hypothesis, token) pairs are kept. A pair whose token is EOS moves to
  the `finished` list and is NOT expanded any more; the rest stay active, so the number
  of active beams can shrink below `beam_size`.
* Length normalisation (GNMT, Wu et al. 2016):
        score = log P(y|x) / lp(len),   lp(len) = ((5 + len) / 6) ** alpha
  Without it, beam search prefers very short outputs (each extra token adds a negative
  log-prob). alpha = 0 disables it (pure log-probability); 0.6 is the GNMT default.
* Stopping: when the best finished score >= the best active score, or no beam is active,
  or `max_len` is reached. With alpha = 0 active scores can only decrease, so this stop
  is exact (beam >= greedy in log-probability). With alpha > 0 it is the usual heuristic.
* beam_size = 1 is exactly greedy decoding.
"""

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F

METASPACE = "\u2581"  # "▁", word-start marker of the course BPE tokenizers


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def detokenize(text: str) -> str:
    """'▁i ▁m ▁pie ces' -> 'i m pieces' (the course tokenizers have no decoder)."""
    if METASPACE not in text:
        return text
    return text.replace(" ", "").replace(METASPACE, " ").strip()


def normalize_text(text: str) -> str:
    """Make free French text look like the training data (lowercase, no accents,
    apostrophes/hyphens -> space, '. ? !' separated by spaces, other punctuation removed)."""
    text = text.replace("\u0153", "oe").replace("\u00e6", "ae")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = re.sub(r"[\u2019'`\-]", " ", text)
    text = re.sub(r"([.?!])", r" \1 ", text)
    text = re.sub(r"[^a-z0-9.?! ]+", " ", text)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Model adapters
# ---------------------------------------------------------------------------

def is_rnn(model: torch.nn.Module) -> bool:
    return model.__class__.__name__ == "RNNSeq2Seq"


class _TransformerStepper:
    """No cache: re-runs the decoder on the whole prefix (simple; sentences are <= 32 tokens)."""

    def __init__(self, model, src: torch.Tensor, layer: int) -> None:
        self.model, self.layer, self.device = model, layer, src.device
        self.memory, self.src_mask = model.encode(src)

    def init_state(self):
        return None

    def step(self, tokens: List[List[int]], state):
        n = len(tokens)
        prefix = torch.tensor(tokens, dtype=torch.long, device=self.device)  # (n, t)
        memory = self.memory.expand(n, -1, -1)
        mask = self.src_mask.expand(n, -1, -1, -1)
        logits, cross = self.model.decode_step(prefix, memory, mask, return_attentions=True)
        attn = cross[self.layer][:, :, -1, :]  # last query row: (n, H, S)
        return F.log_softmax(logits.float(), dim=-1), attn, None

    def reorder(self, state, index: torch.Tensor):
        return None


class _RNNStepper:
    def __init__(self, model, src: torch.Tensor) -> None:
        self.model, self.device = model, src.device
        lengths = (src != model.src_pad_id).sum(dim=1)
        self.enc_out, self.state0, self.src_mask = model.encode(src, lengths)
        self.keys = model.decoder.attention.project_keys(self.enc_out)  # cached W1 h_enc

    def init_state(self):
        return self.state0

    def step(self, tokens: List[List[int]], state):
        n = len(tokens)
        prev = torch.tensor([t[-1] for t in tokens], dtype=torch.long, device=self.device)
        logits, new_state, attn = self.model.decode_step(
            prev, state, self.enc_out.expand(n, -1, -1), self.src_mask.expand(n, -1),
            self.keys.expand(n, -1, -1),
        )
        return F.log_softmax(logits.float(), dim=-1), attn.unsqueeze(1), new_state  # (n,1,S)

    def reorder(self, state, index: torch.Tensor):
        h, c = state
        return h.index_select(1, index), c.index_select(1, index)


def _make_stepper(model, src: torch.Tensor, layer: int):
    return _RNNStepper(model, src) if is_rnn(model) else _TransformerStepper(model, src, layer)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class DecodeResult:
    ids: List[int]                           # generated token ids (no BOS / EOS)
    log_prob: float                          # sum of token log-probs (incl. EOS if produced)
    score: float                             # length-normalised score used for ranking
    attention: Optional[torch.Tensor]        # (T, S) head-averaged; row t produced ids[t]
    attention_heads: Optional[torch.Tensor]  # (T, A, S) A = heads (Transformer, last layer) or 1 (RNN)
    complete: bool                           # True if the hypothesis ended with EOS


@dataclass
class _Hyp:
    tokens: List[int]      # starts with BOS
    logp: float
    attn: List[torch.Tensor]
    score: float = 0.0
    complete: bool = False


def length_penalty_fn(length: int, alpha: float) -> float:
    """GNMT length penalty lp = ((5 + length) / 6) ** alpha (alpha = 0 -> 1.0)."""
    return ((5.0 + length) / 6.0) ** alpha


def _resolve(model, src, bos_id, eos_id, max_len) -> Tuple[torch.Tensor, int, int, int]:
    device = next(model.parameters()).device
    if src.dim() == 1:
        src = src.unsqueeze(0)
    if src.size(0) != 1:
        raise ValueError("Decoding works on ONE source sentence at a time (batch size 1).")
    cfg = model.config
    bos_id = cfg.bos_id if bos_id is None else bos_id
    eos_id = cfg.eos_id if eos_id is None else eos_id
    # Training sequences have at most max_sequence_length tokens including BOS and EOS,
    # so the decoder never saw more than max_sequence_length - 1 generated tokens.
    limit = cfg.max_sequence_length - 1
    max_len = limit if max_len is None else min(max_len, limit)
    return src.to(device), bos_id, eos_id, max_len


def _finalize(hyp_tokens, logp, score, attn_rows, eos_id, complete, keep_attention) -> DecodeResult:
    ids = list(hyp_tokens[1:])
    if ids and ids[-1] == eos_id:
        ids = ids[:-1]
    heads = avg = None
    if keep_attention and ids and attn_rows:
        heads = torch.stack(attn_rows[: len(ids)])  # (T, A, S)
        avg = heads.mean(dim=1)                     # (T, S)
    return DecodeResult(ids, float(logp), float(score), avg, heads, complete)


# ---------------------------------------------------------------------------
# Greedy
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_decode(model, src, bos_id=None, eos_id=None, max_len=None,
                  return_attention=True, layer=-1) -> DecodeResult:
    """Pick the arg-max token at every step until EOS or max_len."""
    model.eval()
    src, bos_id, eos_id, max_len = _resolve(model, src, bos_id, eos_id, max_len)
    stepper = _make_stepper(model, src, layer)
    state = stepper.init_state()
    tokens, logp, rows, complete = [bos_id], 0.0, [], False
    for _ in range(max_len):
        lp, attn, state = stepper.step([tokens], state)
        nxt = int(lp[0].argmax())
        logp += float(lp[0, nxt])
        rows.append(attn[0].detach().cpu())
        tokens.append(nxt)
        if nxt == eos_id:
            complete = True
            break
    return _finalize(tokens, logp, logp, rows, eos_id, complete, return_attention)


# ---------------------------------------------------------------------------
# Beam search
# ---------------------------------------------------------------------------

@torch.no_grad()
def beam_search_decode(model, src, bos_id=None, eos_id=None, beam_size: int = 3,
                       max_len=None, length_penalty: float = 0.6,
                       return_attention=True, layer=-1) -> DecodeResult:
    """Beam search with GNMT length normalisation. See the module docstring."""
    if beam_size < 1:
        raise ValueError("beam_size must be >= 1.")
    model.eval()
    src, bos_id, eos_id, max_len = _resolve(model, src, bos_id, eos_id, max_len)
    stepper = _make_stepper(model, src, layer)
    state = stepper.init_state()

    hyps = [_Hyp([bos_id], 0.0, [])]
    finished: List[_Hyp] = []

    for _ in range(max_len):
        lp, attn, state = stepper.step([h.tokens for h in hyps], state)
        attn_cpu = attn.detach().cpu() if return_attention else None
        vocab = lp.size(1)
        base = torch.tensor([h.logp for h in hyps], device=lp.device).unsqueeze(1)
        flat = (base + lp).reshape(-1)                       # (n * V,)
        top_scores, top_idx = flat.topk(min(beam_size, flat.numel()))

        survivors: List[_Hyp] = []
        parents: List[int] = []
        for score, flat_idx in zip(top_scores.tolist(), top_idx.tolist()):
            b, tok = divmod(flat_idx, vocab)
            rows = hyps[b].attn + ([attn_cpu[b]] if attn_cpu is not None else [])
            new = _Hyp(hyps[b].tokens + [tok], score, rows)
            if tok == eos_id:  # finished hypotheses are never expanded again
                new.complete = True
                new.score = score / length_penalty_fn(len(new.tokens) - 1, length_penalty)
                finished.append(new)
            else:
                survivors.append(new)
                parents.append(b)

        if not survivors:
            break
        state = stepper.reorder(state, torch.tensor(parents, dtype=torch.long, device=lp.device))
        hyps = survivors

        if finished:
            best_done = max(h.score for h in finished)
            best_active = max(h.logp / length_penalty_fn(len(h.tokens) - 1, length_penalty)
                              for h in hyps)
            if best_done >= best_active:
                break
    else:
        # max_len reached: unfinished hypotheses are still candidates.
        for h in hyps:
            h.score = h.logp / length_penalty_fn(len(h.tokens) - 1, length_penalty)
            finished.append(h)

    best = max(finished, key=lambda h: h.score)
    return _finalize(best.tokens, best.logp, best.score, best.attn, eos_id,
                     best.complete, return_attention)


# ---------------------------------------------------------------------------
# Text-level convenience (used by translate_live, visualize, evaluate)
# ---------------------------------------------------------------------------

@dataclass
class TranslationOutput:
    text: str
    source_text: str
    src_ids: List[int]
    src_tokens: List[str]
    out_tokens: List[str]
    result: DecodeResult
    latency_ms: float


def translate_text(model, text: str, src_tok, tgt_tok, beam_size: int = 1,
                   length_penalty: float = 0.6, normalize: bool = False,
                   max_len: Optional[int] = None) -> TranslationOutput:
    from src.data import encode_with_bounds

    if normalize:
        text = normalize_text(text)
    src_ids = encode_with_bounds(src_tok, text, model.config.max_sequence_length)
    src = torch.tensor([src_ids], dtype=torch.long, device=next(model.parameters()).device)
    t0 = time.perf_counter()
    if beam_size <= 1:
        result = greedy_decode(model, src, max_len=max_len)
    else:
        result = beam_search_decode(model, src, beam_size=beam_size, max_len=max_len,
                                    length_penalty=length_penalty)
    latency = (time.perf_counter() - t0) * 1000.0
    return TranslationOutput(
        text=detokenize(tgt_tok.decode(result.ids)),
        source_text=text,
        src_ids=src_ids,
        src_tokens=src_tok.convert_ids_to_tokens(src_ids),
        out_tokens=tgt_tok.convert_ids_to_tokens(result.ids),
        result=result,
        latency_ms=latency,
    )
