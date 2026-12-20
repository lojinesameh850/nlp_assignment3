"""From-scratch BLEU + test-set evaluation of both models (Section 9 — Member 3, Note 6).

BLEU (Papineni et al. 2002)
    p_n  = sum(clipped n-gram matches) / sum(candidate n-grams)     n = 1..4
           (a candidate n-gram is credited at most as often as it occurs in a reference)
    BP   = 1                      if c >= r
           exp(1 - r / c)         if c <  r        (c = candidate length, r = closest reference length)
    BLEU = BP * exp( (1/4) * sum_n log p_n )                          reported x100
Corpus BLEU sums the counts over all sentences BEFORE dividing (not an average of sentence
scores). Sentence BLEU uses add-one smoothing for n >= 2 (Lin & Och 2004) so that short
sentences with no 4-gram match do not collapse to 0.

    python -m src.evaluate --transformer-ckpt checkpoints/transformer_base/best.pt \
        --rnn-ckpt checkpoints/rnn_base/best.pt --beam-sizes 1 3 5 --output outputs/eval_results.json
"""

import argparse
import json
import math
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from src.decode import translate_text

Refs = Union[str, Sequence[str]]


# ---------------------------------------------------------------------------
# BLEU
# ---------------------------------------------------------------------------

def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _stats(hyp: List[str], refs: List[List[str]], max_n: int):
    matches, totals = [0] * max_n, [0] * max_n
    for n in range(1, max_n + 1):
        hyp_counts = _ngrams(hyp, n)
        max_ref: Counter = Counter()
        for ref in refs:
            for gram, cnt in _ngrams(ref, n).items():
                max_ref[gram] = max(max_ref[gram], cnt)
        matches[n - 1] = sum(min(c, max_ref[g]) for g, c in hyp_counts.items())  # clipping
        totals[n - 1] = sum(hyp_counts.values())
    ref_len = min((len(r) for r in refs), key=lambda l: (abs(l - len(hyp)), l))  # closest
    return matches, totals, len(hyp), ref_len


def _bleu_from_stats(matches, totals, hyp_len, ref_len, max_n=4, smooth=False) -> Dict[str, Any]:
    precisions = []
    for n in range(1, max_n + 1):
        m, t = matches[n - 1], totals[n - 1]
        if smooth and n > 1:
            m, t = m + 1, t + 1
        precisions.append(m / t if t > 0 else 0.0)
    if hyp_len == 0:
        bp = 0.0
    else:
        bp = 1.0 if hyp_len >= ref_len else math.exp(1.0 - ref_len / hyp_len)
    if hyp_len == 0 or min(precisions) == 0.0:
        score = 0.0
    else:
        score = bp * math.exp(sum(math.log(p) for p in precisions) / max_n)
    return {"bleu": 100.0 * score, "precisions": [100.0 * p for p in precisions],
            "brevity_penalty": bp, "hyp_len": hyp_len, "ref_len": ref_len}


def _split_refs(refs: Refs) -> List[List[str]]:
    return [refs.split()] if isinstance(refs, str) else [r.split() for r in refs]


def sentence_bleu(hypothesis: str, references: Refs, max_n: int = 4, smooth: bool = True) -> float:
    m, t, hl, rl = _stats(hypothesis.split(), _split_refs(references), max_n)
    return _bleu_from_stats(m, t, hl, rl, max_n, smooth)["bleu"]


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[Refs],
                max_n: int = 4, smooth: bool = False) -> Dict[str, Any]:
    """Corpus-level BLEU (0-100). Returns dict with bleu, precisions, brevity_penalty, lengths."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length.")
    matches, totals, hyp_len, ref_len = [0] * max_n, [0] * max_n, 0, 0
    for hyp, refs in zip(hypotheses, references):
        m, t, hl, rl = _stats(hyp.split(), _split_refs(refs), max_n)
        matches = [a + b for a, b in zip(matches, m)]
        totals = [a + b for a, b in zip(totals, t)]
        hyp_len += hl
        ref_len += rl
    return _bleu_from_stats(matches, totals, hyp_len, ref_len, max_n, smooth)


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model, src_tok, tgt_tok, pairs: Sequence[Tuple[str, str]], beam_size: int = 1,
                   length_penalty: float = 0.6, max_samples: Optional[int] = None,
                   smooth: bool = False) -> Dict[str, Any]:
    """Translate `pairs` (fr, en) and score them. beam_size 1 = greedy."""
    pairs = list(pairs)[:max_samples] if max_samples else list(pairs)
    hyps, latencies = [], []
    for fr, _ in pairs:
        out = translate_text(model, fr, src_tok, tgt_tok, beam_size, length_penalty)
        hyps.append(out.text)
        latencies.append(out.latency_ms)
    refs = [en.strip() for _, en in pairs]
    corpus = corpus_bleu(hyps, refs, smooth=smooth)
    sent = [sentence_bleu(h, r) for h, r in zip(hyps, refs)]
    return {
        "beam_size": beam_size,
        "corpus_bleu": corpus["bleu"],
        "mean_sentence_bleu": sum(sent) / max(len(sent), 1),
        "precisions": corpus["precisions"],
        "brevity_penalty": corpus["brevity_penalty"],
        "hyp_len": corpus["hyp_len"],
        "ref_len": corpus["ref_len"],
        "exact_match": sum(h == r for h, r in zip(hyps, refs)) / max(len(refs), 1),
        "avg_latency_ms": sum(latencies) / max(len(latencies), 1),
        "num_sentences": len(pairs),
        "hypotheses": hyps,
    }


def load_resources(info: Dict[str, Any], src_tok: Optional[str] = None, tgt_tok: Optional[str] = None,
                   test_src: Optional[str] = None, test_tgt: Optional[str] = None):
    """Tokenizers + test pairs, taken from the checkpoint metadata unless overridden."""
    from src.data import build_synthetic_demo_data, load_bpe_tokenizer, load_parallel_pairs

    data_args = info["metadata"].get("data_args", {})
    if data_args.get("synthetic") and not (src_tok and tgt_tok):
        _, s_tok, t_tok, pairs = build_synthetic_demo_data()
        return s_tok, t_tok, list(pairs)
    s_tok = load_bpe_tokenizer(src_tok or data_args["src_tok"])
    t_tok = load_bpe_tokenizer(tgt_tok or data_args["tgt_tok"])
    path = test_src or data_args.get("test_src")
    tgt_path = test_tgt if test_src else data_args.get("test_tgt")
    pairs = load_parallel_pairs(path, tgt_path) if path else []
    return s_tok, t_tok, pairs


def _markdown_samples(samples: List[Dict[str, str]], names: List[str]) -> str:
    head = ["#", "Source (FR)", "Reference (EN)"] + names
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, s in enumerate(samples, 1):
        cells = [str(i), s["source"], s["reference"]] + [s.get(n, "") for n in names]
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    from src.checkpoint import build_model_from_checkpoint

    p = argparse.ArgumentParser(description="BLEU evaluation (greedy vs beam) for both models.")
    p.add_argument("--transformer-ckpt")
    p.add_argument("--rnn-ckpt")
    p.add_argument("--beam-sizes", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--length-penalty", type=float, default=0.6)
    p.add_argument("--output", default="outputs/eval_results.json")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--num-samples", type=int, default=15, help="rows in the qualitative table")
    p.add_argument("--smooth", action="store_true", help="smoothed CORPUS bleu (default off)")
    p.add_argument("--device", default=None)
    for name in ["src-tok", "tgt-tok", "test-src", "test-tgt"]:
        p.add_argument(f"--{name}", default=None)
    args = p.parse_args(argv)

    ckpts = {k: v for k, v in [("Transformer", args.transformer_ckpt), ("RNN", args.rnn_ckpt)] if v}
    if not ckpts:
        raise SystemExit("Give at least one of --transformer-ckpt / --rnn-ckpt.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    results: Dict[str, Any] = {}
    hyps_by_model: Dict[str, List[str]] = {}
    pairs: List[Tuple[str, str]] = []
    top_beam = max(args.beam_sizes)

    for name, path in ckpts.items():
        model, info = build_model_from_checkpoint(path, device)
        src_tok, tgt_tok, model_pairs = load_resources(
            info, args.src_tok, args.tgt_tok, args.test_src, args.test_tgt)
        if not pairs:
            pairs = model_pairs
        if not pairs:
            raise SystemExit("No test data found: pass --test-src (and --test-tgt).")
        entry: Dict[str, Any] = {"checkpoint": path, "epoch": info["epoch"],
                                 "best_val_loss": info["best_val_loss"],
                                 "params": model.count_parameters(), "decoding": {}}
        for k in args.beam_sizes:
            label = "greedy" if k == 1 else f"beam_{k}"
            t0 = time.time()
            res = evaluate_model(model, src_tok, tgt_tok, pairs, k, args.length_penalty,
                                 args.max_samples, args.smooth)
            if k == top_beam:
                hyps_by_model[name] = res["hypotheses"]
            res.pop("hypotheses")
            entry["decoding"][label] = res
            print(f"{name:<12s} {label:<8s} corpus BLEU {res['corpus_bleu']:6.2f} | "
                  f"mean sent-BLEU {res['mean_sentence_bleu']:6.2f} | BP {res['brevity_penalty']:.3f} | "
                  f"{res['avg_latency_ms']:.1f} ms/sent | {time.time() - t0:.0f}s")
        results[name] = entry

    n = min(args.num_samples, len(pairs))
    samples = []
    for i in range(n):
        row = {"source": pairs[i][0], "reference": pairs[i][1]}
        for name, hyps in hyps_by_model.items():
            row[name] = hyps[i]
        samples.append(row)
    results["samples"] = samples
    results["settings"] = {"beam_sizes": args.beam_sizes, "length_penalty": args.length_penalty,
                           "samples_table_beam": top_beam}

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    md_path = os.path.splitext(args.output)[0] + "_samples.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_markdown_samples(samples, list(hyps_by_model)))
    full_path = os.path.splitext(args.output)[0] + "_translations.jsonl"
    with open(full_path, "w", encoding="utf-8") as f:
        for i, (fr, en) in enumerate(pairs[: len(next(iter(hyps_by_model.values())))]):
            row = {"fr": fr, "reference": en}
            row.update({m: h[i] for m, h in hyps_by_model.items()})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nSaved {args.output}, {md_path}, {full_path}")
    return results


if __name__ == "__main__":
    main()
