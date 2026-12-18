"""Data pipeline, BPE tokenization, dynamic padding & masks (Section 1 — Member 1).

STRICT NOTE 1 COMPLIANCE:
    The `transformers` library is imported ONLY inside `load_bpe_tokenizer()`
    and ONLY for tokenizer classes (`AutoTokenizer`, `PreTrainedTokenizerFast`).
    No model, layer, loss, or generation utility from `transformers` is used.

UNIFIED MASK CONVENTION (shared with Member 2 & Member 3):
    Boolean tensors where:
        True  = VALID token (keep / attend)
        False = MASKED token (padding or future position / ignore)
"""

import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from src.config import DataConfig

DATASET_DRIVE_URL = (
    "https://drive.google.com/drive/folders/1DUIB2dSLI2sNieaIqi54biB27IUUbFBh?usp=sharing"
)


# ---------------------------------------------------------------------------
# Tokenizer wrapper (real HuggingFace BPE tokenizers + offline test fallback)
# ---------------------------------------------------------------------------

class TokenizerAdapter:
    """Thin uniform interface over a BPE tokenizer.

    Works with HuggingFace `PreTrainedTokenizerBase` objects (loaded ONLY for
    tokenization per Note 1) as well as `SimpleDemoTokenizer` for offline tests.
    """

    def __init__(
        self,
        backend: object,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        unk_id: int,
        vocab_size: int,
    ) -> None:
        self._backend = backend
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.unk_id = int(unk_id)
        self.vocab_size = int(vocab_size)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Encode a string into token IDs (special tokens added by Dataset)."""
        if isinstance(self._backend, SimpleDemoTokenizer):
            return self._backend.encode(text, add_special_tokens=add_special_tokens)
        return list(self._backend.encode(text, add_special_tokens=add_special_tokens))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into readable text."""
        if isinstance(self._backend, SimpleDemoTokenizer):
            return self._backend.decode(ids, skip_special_tokens=skip_special_tokens)
        return self._backend.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        """Return subword token strings (used for attention heatmaps — Note 7)."""
        if isinstance(self._backend, SimpleDemoTokenizer):
            return self._backend.convert_ids_to_tokens(ids)
        return list(self._backend.convert_ids_to_tokens(list(ids)))

    def __len__(self) -> int:
        return self.vocab_size


class SimpleDemoTokenizer:
    """Minimal word-level tokenizer used ONLY for offline tests & dry runs.

    NOT a replacement for the provided course BPE tokenizers during real
    training/evaluation.
    """

    SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

    def __init__(self, texts: Iterable[str]) -> None:
        vocab: List[str] = list(self.SPECIAL_TOKENS)
        seen = set(vocab)
        for text in texts:
            for tok in self._tokenize(text):
                if tok not in seen:
                    seen.add(tok)
                    vocab.append(tok)
        self.id_to_tok: List[str] = vocab
        self.tok_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(vocab)}
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        # Separate basic punctuation so short French/English demo pairs align cleanly.
        for ch in [".", ",", "!", "?", ";", ":", "'"]:
            text = text.replace(ch, f" {ch} ")
        return [t for t in text.strip().lower().split() if t]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_tok)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [self.tok_to_id.get(t, self.unk_id) for t in self._tokenize(text)]
        if add_special_tokens:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        special = {self.pad_id, self.bos_id, self.eos_id}
        tokens: List[str] = []
        for idx in ids:
            idx = int(idx)
            if skip_special_tokens and idx in special:
                continue
            tokens.append(self.id_to_tok[idx] if 0 <= idx < len(self.id_to_tok) else "<unk>")
        return " ".join(tokens)

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        return [
            self.id_to_tok[int(i)] if 0 <= int(i) < len(self.id_to_tok) else "<unk>"
            for i in ids
        ]

    def as_adapter(self) -> TokenizerAdapter:
        return TokenizerAdapter(
            backend=self,
            pad_id=self.pad_id,
            bos_id=self.bos_id,
            eos_id=self.eos_id,
            unk_id=self.unk_id,
            vocab_size=self.vocab_size,
        )


def _resolve_special_id(tok: object, candidates: Sequence[str], fallback_attr: str) -> Optional[int]:
    """Find a special token ID from either tokenizer attributes or common token names."""
    attr_val = getattr(tok, fallback_attr, None)
    if attr_val is not None:
        return int(attr_val)
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for token_str in candidates:
        if token_str in vocab:
            return int(vocab[token_str])
    return None


def load_bpe_tokenizer(path: str) -> TokenizerAdapter:
    """Load a provided French or English BPE tokenizer using `transformers`.

    Accepts either:
      - a directory containing tokenizer files (`AutoTokenizer.from_pretrained`)
      - a single `tokenizer.json` file (`PreTrainedTokenizerFast`)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tokenizer path not found: '{path}'.\n"
            f"Download the course dataset & BPE tokenizers from:\n  {DATASET_DRIVE_URL}"
        )

    # Note 1: Import ONLY tokenizer classes from `transformers`.
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if os.path.isfile(path) and path.endswith(".json"):
        tok = PreTrainedTokenizerFast(tokenizer_file=path)
    else:
        tok = AutoTokenizer.from_pretrained(path, use_fast=True)

    pad_id = _resolve_special_id(tok, ["<pad>", "[PAD]", "<|pad|>"], "pad_token_id")
    bos_id = _resolve_special_id(tok, ["<bos>", "<s>", "[CLS]", "<sos>", "<|bos|>"], "bos_token_id")
    eos_id = _resolve_special_id(tok, ["<eos>", "</s>", "[SEP]", "<|eos|>"], "eos_token_id")
    unk_id = _resolve_special_id(tok, ["<unk>", "[UNK]", "<|unk|>"], "unk_token_id")

    if bos_id is None and hasattr(tok, "cls_token_id") and tok.cls_token_id is not None:
        bos_id = int(tok.cls_token_id)
    if eos_id is None and hasattr(tok, "sep_token_id") and tok.sep_token_id is not None:
        eos_id = int(tok.sep_token_id)

    missing = [
        name
        for name, val in [("pad_id", pad_id), ("bos_id", bos_id), ("eos_id", eos_id)]
        if val is None
    ]
    if missing:
        raise ValueError(
            f"Tokenizer at '{path}' is missing required special token IDs: {missing}. "
            "Check the tokenizer's vocab/special_tokens_map.json."
        )

    if unk_id is None:
        unk_id = pad_id

    # Keep pad/bos/eos attributes populated on the backend object as well.
    return TokenizerAdapter(
        backend=tok,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        unk_id=unk_id,
        vocab_size=len(tok),
    )


# ---------------------------------------------------------------------------
# Parallel dataset loading (supports .txt pairs, .csv, .tsv, .json, .jsonl)
# ---------------------------------------------------------------------------

def _pick_column(keys: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {k.lower(): k for k in keys}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def load_parallel_pairs(
    src_path: str,
    tgt_path: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """Load parallel (French, English) sentence pairs from disk.

    Supported formats:
      1. Two aligned line-by-line text files: `(src_path, tgt_path)`
      2. A single `.csv` or `.tsv` file with French/English columns
      3. A single `.json` or `.jsonl` file of dicts (e.g. `{"fr": ..., "en": ...}`)
    """
    if not os.path.exists(src_path):
        raise FileNotFoundError(
            f"Dataset file not found: '{src_path}'.\n"
            f"Download the dataset from:\n  {DATASET_DRIVE_URL}"
        )

    src_candidates = ("fr", "french", "src", "source")
    tgt_candidates = ("en", "english", "tgt", "target", "translation")
    pairs: List[Tuple[str, str]] = []

    if tgt_path is not None:
        if not os.path.exists(tgt_path):
            raise FileNotFoundError(
                f"Target dataset file not found: '{tgt_path}'.\n"
                f"Download the dataset from:\n  {DATASET_DRIVE_URL}"
            )
        with open(src_path, "r", encoding="utf-8") as f_src, open(
            tgt_path, "r", encoding="utf-8"
        ) as f_tgt:
            for src_line, tgt_line in zip(f_src, f_tgt):
                s = src_line.strip()
                t = tgt_line.strip()
                if s and t:
                    pairs.append((s, t))
                if max_samples is not None and len(pairs) >= max_samples:
                    break
        return pairs

    ext = os.path.splitext(src_path)[1].lower()
    if ext in {".csv", ".tsv"}:
        delimiter = "\t" if ext == ".tsv" else ","
        with open(src_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            if not reader.fieldnames:
                raise ValueError(f"Empty or headerless tabular file: '{src_path}'.")
            src_col = _pick_column(reader.fieldnames, src_candidates)
            tgt_col = _pick_column(reader.fieldnames, tgt_candidates)
            if src_col is None or tgt_col is None:
                raise ValueError(
                    f"Could not identify French/English columns in {reader.fieldnames}."
                )
            for row in reader:
                s = (row[src_col] or "").strip()
                t = (row[tgt_col] or "").strip()
                if s and t:
                    pairs.append((s, t))
                if max_samples is not None and len(pairs) >= max_samples:
                    break
        return pairs

    if ext == ".jsonl":
        with open(src_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "translation" in obj and isinstance(obj["translation"], dict):
                    obj = obj["translation"]
                src_col = _pick_column(list(obj.keys()), src_candidates)
                tgt_col = _pick_column(list(obj.keys()), tgt_candidates)
                if src_col is None or tgt_col is None:
                    raise ValueError(f"Could not find fr/en keys in record: {list(obj.keys())}.")
                s, t = str(obj[src_col]).strip(), str(obj[tgt_col]).strip()
                if s and t:
                    pairs.append((s, t))
                if max_samples is not None and len(pairs) >= max_samples:
                    break
        return pairs

    if ext == ".json":
        with open(src_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        for obj in records:
            if "translation" in obj and isinstance(obj["translation"], dict):
                obj = obj["translation"]
            src_col = _pick_column(list(obj.keys()), src_candidates)
            tgt_col = _pick_column(list(obj.keys()), tgt_candidates)
            if src_col is None or tgt_col is None:
                raise ValueError(f"Could not find fr/en keys in record: {list(obj.keys())}.")
            s, t = str(obj[src_col]).strip(), str(obj[tgt_col]).strip()
            if s and t:
                pairs.append((s, t))
            if max_samples is not None and len(pairs) >= max_samples:
                break
        return pairs

    raise ValueError(
        f"Unsupported format for '{src_path}'. Pass both src_path & tgt_path for "
        "plain text files, or use .csv / .tsv / .json / .jsonl."
    )


# ---------------------------------------------------------------------------
# Dataset, dynamic padding collate_fn & attention mask builders
# ---------------------------------------------------------------------------

@dataclass
class Batch:
    """Standardized batch structure shared across all 3 team members."""

    src: torch.Tensor          # (B, S) source token IDs including BOS/EOS & PAD
    tgt: torch.Tensor          # (B, T_full) target token IDs including BOS/EOS & PAD
    tgt_in: torch.Tensor       # (B, T_full - 1) decoder inputs: tgt[:, :-1]
    tgt_out: torch.Tensor      # (B, T_full - 1) shifted loss targets: tgt[:, 1:]
    src_lengths: torch.Tensor  # (B,) unpadded source lengths (for Bi-LSTM packing)
    tgt_lengths: torch.Tensor  # (B,) unpadded full target lengths

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            src=self.src.to(device),
            tgt=self.tgt.to(device),
            tgt_in=self.tgt_in.to(device),
            tgt_out=self.tgt_out.to(device),
            src_lengths=self.src_lengths.to(device),
            tgt_lengths=self.tgt_lengths.to(device),
        )


def encode_with_bounds(
    tokenizer: TokenizerAdapter,
    text: str,
    max_sequence_length: int,
) -> List[int]:
    """Tokenize, truncate content to `max_sequence_length - 2`, and add BOS/EOS.

    Guarantees:
      - output always starts with `bos_id` and ends with `eos_id`
      - `len(output) <= max_sequence_length` (safe for learned positional embeddings)
    """
    if max_sequence_length < 2:
        raise ValueError("max_sequence_length must be at least 2 to hold BOS and EOS.")
    content_ids = tokenizer.encode(text, add_special_tokens=False)
    content_ids = content_ids[: max_sequence_length - 2]
    return [tokenizer.bos_id] + content_ids + [tokenizer.eos_id]


class TranslationDataset(Dataset):
    """PyTorch Dataset storing tokenized (French, English) pairs."""

    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        src_tokenizer: TokenizerAdapter,
        tgt_tokenizer: TokenizerAdapter,
        max_sequence_length: int = 32,
        pretokenize: bool = True,
    ) -> None:
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_sequence_length = max_sequence_length
        self.pretokenize = pretokenize

        if pretokenize:
            self.encoded_pairs: List[Tuple[List[int], List[int]]] = [
                (
                    encode_with_bounds(src_tokenizer, src, max_sequence_length),
                    encode_with_bounds(tgt_tokenizer, tgt, max_sequence_length),
                )
                for src, tgt in pairs
            ]
            self.raw_pairs: Sequence[Tuple[str, str]] = []
        else:
            self.encoded_pairs = []
            self.raw_pairs = pairs

    def __len__(self) -> int:
        return len(self.encoded_pairs) if self.pretokenize else len(self.raw_pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pretokenize:
            src_ids, tgt_ids = self.encoded_pairs[idx]
        else:
            src_text, tgt_text = self.raw_pairs[idx]
            src_ids = encode_with_bounds(self.src_tokenizer, src_text, self.max_sequence_length)
            tgt_ids = encode_with_bounds(self.tgt_tokenizer, tgt_text, self.max_sequence_length)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def _pad_sequences(seqs: Sequence[torch.Tensor], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamically pad a list of 1D LongTensors to the longest length in the batch."""
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.full((len(seqs), max_len), fill_value=pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = s
    return padded, lengths


def make_collate_fn(src_pad_id: int, tgt_pad_id: int):
    """Create a DataLoader `collate_fn` that pads dynamically and shifts targets."""

    def collate_fn(samples: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> Batch:
        src_seqs, tgt_seqs = zip(*samples)
        src, src_lengths = _pad_sequences(src_seqs, src_pad_id)
        tgt, tgt_lengths = _pad_sequences(tgt_seqs, tgt_pad_id)
        return Batch(
            src=src,
            tgt=tgt,
            tgt_in=tgt[:, :-1].contiguous(),
            tgt_out=tgt[:, 1:].contiguous(),
            src_lengths=src_lengths,
            tgt_lengths=tgt_lengths,
        )

    return collate_fn


def create_padding_mask(seq: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Create a Transformer padding mask: shape `(B, 1, 1, L)`, dtype `bool`.

    True = valid token (attend), False = padding token (ignore).
    """
    return (seq != pad_id).unsqueeze(1).unsqueeze(2)


def create_causal_mask(seq_len: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Create a lower-triangular causal mask: shape `(1, 1, L, L)`, dtype `bool`.

    Position `i` may attend only to positions `j <= i` (cannot peek at future tokens).
    """
    mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def create_decoder_mask(tgt: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Combine causal mask and target padding mask: shape `(B, 1, T, T)`, dtype `bool`."""
    pad_mask = create_padding_mask(tgt, pad_id)  # (B, 1, 1, T)
    causal_mask = create_causal_mask(tgt.size(1), device=tgt.device)  # (1, 1, T, T)
    return pad_mask & causal_mask


def create_rnn_padding_mask(seq: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Create a 2D padding mask `(B, L)` for Member 2's Additive Attention."""
    return seq != pad_id


def compute_dataset_stats(dataset: TranslationDataset) -> Dict[str, float]:
    """Return quick summary statistics (useful for sanity checks & lab report)."""
    src_lens = [len(s) for s, _ in dataset]
    tgt_lens = [len(t) for _, t in dataset]
    return {
        "num_pairs": len(dataset),
        "src_min_len": min(src_lens),
        "src_avg_len": round(sum(src_lens) / max(len(src_lens), 1), 2),
        "src_max_len": max(src_lens),
        "tgt_min_len": min(tgt_lens),
        "tgt_avg_len": round(sum(tgt_lens) / max(len(tgt_lens), 1), 2),
        "tgt_max_len": max(tgt_lens),
    }


def build_dataloaders(
    data_cfg: DataConfig,
    src_tokenizer: Optional[TokenizerAdapter] = None,
    tgt_tokenizer: Optional[TokenizerAdapter] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, TokenizerAdapter, TokenizerAdapter]:
    """Build train/val/test DataLoaders from disk paths in `DataConfig`."""
    if src_tokenizer is None:
        if not data_cfg.src_tokenizer_path:
            raise ValueError("data_cfg.src_tokenizer_path must be set.")
        src_tokenizer = load_bpe_tokenizer(data_cfg.src_tokenizer_path)
    if tgt_tokenizer is None:
        if not data_cfg.tgt_tokenizer_path:
            raise ValueError("data_cfg.tgt_tokenizer_path must be set.")
        tgt_tokenizer = load_bpe_tokenizer(data_cfg.tgt_tokenizer_path)

    if not data_cfg.train_src or not data_cfg.val_src or not data_cfg.test_src:
        raise ValueError("train_src, val_src, and test_src must be set in DataConfig.")

    train_pairs = load_parallel_pairs(
        data_cfg.train_src, data_cfg.train_tgt, max_samples=data_cfg.max_train_samples
    )
    val_pairs = load_parallel_pairs(
        data_cfg.val_src, data_cfg.val_tgt, max_samples=data_cfg.max_val_samples
    )
    test_pairs = load_parallel_pairs(
        data_cfg.test_src, data_cfg.test_tgt, max_samples=data_cfg.max_test_samples
    )

    train_ds = TranslationDataset(
        train_pairs, src_tokenizer, tgt_tokenizer, data_cfg.max_sequence_length
    )
    val_ds = TranslationDataset(
        val_pairs, src_tokenizer, tgt_tokenizer, data_cfg.max_sequence_length
    )
    test_ds = TranslationDataset(
        test_pairs, src_tokenizer, tgt_tokenizer, data_cfg.max_sequence_length
    )

    collate = make_collate_fn(src_tokenizer.pad_id, tgt_tokenizer.pad_id)
    gen = torch.Generator().manual_seed(data_cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=data_cfg.num_workers,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=data_cfg.num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=data_cfg.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=data_cfg.num_workers,
    )
    return train_loader, val_loader, test_loader, src_tokenizer, tgt_tokenizer


# ---------------------------------------------------------------------------
# Offline synthetic mini-dataset (sanity checks & live smoke demos ONLY)
# ---------------------------------------------------------------------------

SYNTHETIC_DEMO_PAIRS: List[Tuple[str, str]] = [
    ("bonjour le monde.", "hello world."),
    ("comment allez vous ?", "how are you ?"),
    ("je vais bien merci.", "i am fine thank you."),
    ("je suis un etudiant.", "i am a student."),
    ("il aime la musique.", "he likes music."),
    ("elle lit un livre.", "she reads a book."),
    ("nous aimons le cafe.", "we love coffee."),
    ("le chat dort sur le lit.", "the cat sleeps on the bed."),
    ("le chien court dans le parc.", "the dog runs in the park."),
    ("la maison est tres grande.", "the house is very big."),
    ("le ciel est bleu aujourd hui.", "the sky is blue today."),
    ("il pleut ce matin.", "it is raining this morning."),
    ("bonne nuit mon ami.", "good night my friend."),
    ("a demain matin.", "see you tomorrow morning."),
    ("ou est la gare ?", "where is the train station ?"),
    ("je voudrais un cafe.", "i would like a coffee."),
    ("ce livre est tres bon.", "this book is very good."),
    ("elle parle francais et anglais.", "she speaks french and english."),
    ("nous allons a l ecole.", "we go to school."),
    ("ils jouent au football.", "they play football."),
    ("j aime apprendre les langues.", "i like learning languages."),
    ("le train arrive bientot.", "the train arrives soon."),
    ("la voiture est rouge.", "the car is red."),
    ("mon frere travaille ici.", "my brother works here."),
    ("ma soeur habite a paris.", "my sister lives in paris."),
    ("merci beaucoup pour votre aide.", "thank you very much for your help."),
    ("c est une bonne idee.", "it is a good idea."),
    ("je ne comprends pas.", "i do not understand."),
    ("pouvez vous repeter ?", "can you repeat ?"),
    ("quel age avez vous ?", "how old are you ?"),
    ("il fait beau aujourd hui.", "the weather is nice today."),
    ("la nourriture est delicieuse.", "the food is delicious."),
]


def build_synthetic_demo_data(
    batch_size: int = 8,
    max_sequence_length: int = 32,
) -> Tuple[DataLoader, TokenizerAdapter, TokenizerAdapter, List[Tuple[str, str]]]:
    """Build an in-memory synthetic French->English DataLoader for smoke tests."""
    src_texts = [s for s, _ in SYNTHETIC_DEMO_PAIRS]
    tgt_texts = [t for _, t in SYNTHETIC_DEMO_PAIRS]
    src_tok = SimpleDemoTokenizer(src_texts).as_adapter()
    tgt_tok = SimpleDemoTokenizer(tgt_texts).as_adapter()
    ds = TranslationDataset(
        SYNTHETIC_DEMO_PAIRS,
        src_tok,
        tgt_tok,
        max_sequence_length=max_sequence_length,
    )
    collate = make_collate_fn(src_tok.pad_id, tgt_tok.pad_id)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    return loader, src_tok, tgt_tok, SYNTHETIC_DEMO_PAIRS
