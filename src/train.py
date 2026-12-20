"""Shared training & validation engine for both models (Section 7 — Member 2).

Objective: minimise the token-level cross-entropy
    L = sum_t -log P(y_t | y_1..y_{t-1}, source)
with gradients flowing through both the encoder and the decoder. Padding positions
are excluded from the loss via `ignore_index=pad_id`, and gradient-norm clipping
guards the recurrent layers against exploding gradients.

Examples:
    python -m src.train --model rnn --synthetic --epochs 30 --output-dir checkpoints/rnn_demo
    python -m src.train --model transformer --output-dir checkpoints/transformer_base \
        --src-tok data/tokenizer_fr --tgt-tok data/tokenizer_en \
        --train-src data/train.fr --train-tgt data/train.en \
        --val-src data/val.fr --val-tgt data/val.en --test-src data/test.fr --test-tgt data/test.en
    python -m src.train --model rnn --resume checkpoints/rnn_base/latest.pt --epochs 15
"""

import argparse
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.checkpoint import CheckpointManager, build_model, load_checkpoint
from src.config import DataConfig, RNNConfig, TransformerConfig
from src.data import (
    Batch,
    TokenizerAdapter,
    build_dataloaders,
    build_synthetic_demo_data,
    load_bpe_tokenizer,
    make_collate_fn,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def perplexity(loss: float) -> float:
    """PPL = exp(average per-token cross-entropy); capped to avoid overflow."""
    return math.exp(min(loss, 50.0))


def model_logits(model: nn.Module, batch: Batch, teacher_forcing_ratio: float = 1.0) -> torch.Tensor:
    """Hide the small signature difference between the two models."""
    if model.__class__.__name__ == "RNNSeq2Seq":
        return model(
            batch.src,
            batch.tgt_in,
            src_lengths=batch.src_lengths,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )
    return model(batch.src, batch.tgt_in)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    clip_norm: float = 1.0,
    teacher_forcing_ratio: float = 1.0,
) -> float:
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates.

    Returns the average loss PER REAL (non-pad) TARGET TOKEN over the whole epoch.
    """
    training = optimizer is not None
    model.train(training)
    pad_id = criterion.ignore_index
    total_loss, total_tokens = 0.0, 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device)
            # Validation always uses teacher forcing so the loss is comparable across epochs.
            tf = teacher_forcing_ratio if training else 1.0
            logits = model_logits(model, batch, tf)  # (B, T, V)
            # CrossEntropyLoss expects (N, V) vs (N,): flatten batch and time.
            loss = criterion(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                if clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()

            # `loss` is a mean over this batch's real tokens -> re-weight by token count.
            n_tokens = int((batch.tgt_out != pad_id).sum().item())
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

    return total_loss / max(total_tokens, 1)


# ---------------------------------------------------------------------------
# Configuration from CLI
# ---------------------------------------------------------------------------

def build_config(args: argparse.Namespace, src_tok: TokenizerAdapter, tgt_tok: TokenizerAdapter):
    """Start from the PDF baseline dataclass and override only the flags the user passed."""
    common = dict(
        src_vocab_size=src_tok.vocab_size,
        tgt_vocab_size=tgt_tok.vocab_size,
        pad_id=src_tok.pad_id,
        tgt_pad_id=tgt_tok.pad_id,
        # BOS/EOS are used by the DECODER, so take them from the target tokenizer.
        bos_id=tgt_tok.bos_id,
        eos_id=tgt_tok.eos_id,
    )
    overrides = {
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_epochs": args.epochs,
        "max_sequence_length": args.max_len,
        "hidden_size": args.hidden_size,
    }
    if args.model == "transformer":
        overrides.update(
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.heads,
            num_encoder_layers=args.enc_layers,
            num_decoder_layers=args.dec_layers,
            hidden_dropout_prob=args.dropout,
        )
        if args.hidden_size is not None and args.intermediate_size is None:
            overrides["intermediate_size"] = 4 * args.hidden_size  # PDF: 32 x 4
        config_cls = TransformerConfig
    else:
        overrides.update(
            embed_size=args.embed_size,
            num_layers=args.num_layers,
            lstm_dropout=args.dropout,
            encoder_bidirectional=args.bidirectional,
        )
        config_cls = RNNConfig
    common.update({k: v for k, v in overrides.items() if v is not None})
    return config_cls(**common)


def load_tokenizers_and_data(args: argparse.Namespace, batch_size: int, max_len: int):
    """Returns (train_loader, val_loader, test_loader or None, src_tok, tgt_tok)."""
    if args.synthetic:
        train_loader, src_tok, tgt_tok, _ = build_synthetic_demo_data(
            batch_size=batch_size, max_sequence_length=max_len
        )
        # The synthetic set is a 32-sentence smoke test: validate on the same sentences.
        val_loader = DataLoader(
            train_loader.dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=make_collate_fn(src_tok.pad_id, tgt_tok.pad_id),
        )
        return train_loader, val_loader, None, src_tok, tgt_tok

    required = ["src_tok", "tgt_tok", "train_src", "val_src", "test_src"]
    missing = [r for r in required if getattr(args, r) is None]
    if missing:
        raise SystemExit(
            f"Missing data arguments {['--' + m.replace('_', '-') for m in missing]} "
            "(or pass --synthetic for the offline smoke test)."
        )
    data_cfg = DataConfig(
        src_tokenizer_path=args.src_tok,
        tgt_tokenizer_path=args.tgt_tok,
        train_src=args.train_src,
        train_tgt=args.train_tgt,
        val_src=args.val_src,
        val_tgt=args.val_tgt,
        test_src=args.test_src,
        test_tgt=args.test_tgt,
        max_sequence_length=max_len,
        batch_size=batch_size,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
    )
    src_tok = load_bpe_tokenizer(args.src_tok)
    tgt_tok = load_bpe_tokenizer(args.tgt_tok)
    return build_dataloaders(data_cfg, src_tok, tgt_tok)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> List[Dict[str, Any]]:
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    resume_info = None
    if args.resume:
        # Peek at the checkpoint first: the architecture MUST come from it, not from the CLI.
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        args.model = ckpt["model_type"]
        # Reuse the same data paths the run was started with (unless overridden on the CLI).
        for key, value in ckpt.get("metadata", {}).get("data_args", {}).items():
            if getattr(args, key, None) is None:
                setattr(args, key, value)
        config_cls = TransformerConfig if args.model == "transformer" else RNNConfig
        config = config_cls.from_dict(ckpt["config"])
        if args.epochs is not None:
            config.max_epochs = args.epochs  # allow extending training
        train_loader, val_loader, test_loader, src_tok, tgt_tok = load_tokenizers_and_data(
            args, config.batch_size, config.max_sequence_length
        )
    else:
        bs = args.batch_size or 32
        max_len = args.max_len or 32
        train_loader, val_loader, test_loader, src_tok, tgt_tok = load_tokenizers_and_data(
            args, bs, max_len
        )
        config = build_config(args, src_tok, tgt_tok)

    if args.output_dir is None:
        # Resuming continues in the same folder; a new run gets checkpoints/<model>_base.
        args.output_dir = (
            os.path.dirname(os.path.abspath(args.resume)) if args.resume
            else os.path.join("checkpoints", f"{args.model}_base")
        )
    manager = CheckpointManager(args.output_dir)

    model = build_model(args.model, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
        if args.scheduler == "plateau"
        else None
    )
    criterion = nn.CrossEntropyLoss(ignore_index=config.tgt_pad_id)

    start_epoch, best_val_loss, history = 1, float("inf"), []
    if args.resume:
        resume_info = load_checkpoint(args.resume, model, optimizer, device, scheduler)
        start_epoch = resume_info["epoch"] + 1
        best_val_loss = resume_info["best_val_loss"]
        history = [h for h in manager.load_history() if h["epoch"] < start_epoch]

    metadata = {
        "data_args": {
            k: getattr(args, k)
            for k in ["synthetic", "src_tok", "tgt_tok", "train_src", "train_tgt", "val_src",
                      "val_tgt", "test_src", "test_tgt", "max_train_samples",
                      "max_val_samples", "max_test_samples"]
        },
        "seed": args.seed,
        "teacher_forcing_ratio": args.teacher_forcing,
        "clip_norm": args.clip,
    }

    print("=" * 72)
    print(f"Training {args.model.upper()} | device={device} | params={model.count_parameters():,}")
    print(f"Config: {config.to_dict()}")
    print(f"Batches/epoch: train={len(train_loader)} val={len(val_loader)} | output: {args.output_dir}")
    if resume_info:
        print(f"Resumed from {args.resume} (finished epoch {resume_info['epoch']}, "
              f"best val loss {best_val_loss:.4f})")
    print("=" * 72)

    epochs_without_improvement = 0
    for epoch in range(start_epoch, config.max_epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(
            model, train_loader, criterion, device, optimizer, args.clip, args.teacher_forcing
        )
        val_loss = run_epoch(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val_loss)

        best_val_loss, is_best = manager.save_epoch(
            model, optimizer, epoch, val_loss, best_val_loss, config, metadata, scheduler
        )
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_ppl": round(perplexity(train_loss), 3),
            "val_loss": round(val_loss, 5),
            "val_ppl": round(perplexity(val_loss), 3),
            "lr": lr,
            "time_sec": round(time.time() - t0, 2),
            "is_best": is_best,
        }
        history.append(record)
        manager.save_history(history)
        print(
            f"Epoch {epoch:3d}/{config.max_epochs} | train loss {train_loss:.4f} "
            f"(ppl {record['train_ppl']:.2f}) | val loss {val_loss:.4f} "
            f"(ppl {record['val_ppl']:.2f}) | lr {lr:.1e} | {record['time_sec']:.1f}s"
            f"{'  * best' if is_best else ''}"
        )

        epochs_without_improvement = 0 if is_best else epochs_without_improvement + 1
        if args.early_stopping > 0 and epochs_without_improvement >= args.early_stopping:
            print(f"Early stopping: no val improvement for {args.early_stopping} epochs.")
            break

    if test_loader is not None and os.path.exists(manager.best_path):
        load_checkpoint(manager.best_path, model, map_location=device)
        test_loss = run_epoch(model, test_loader, criterion, device)
        print(f"Test loss (best.pt): {test_loss:.4f} | test ppl {perplexity(test_loss):.2f}")

    print(f"Best val loss {best_val_loss:.4f} -> {manager.best_path}")
    return history


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Transformer or RNN seq2seq model.")
    p.add_argument("--model", choices=["transformer", "rnn"], default="rnn")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--resume", default=None, help="Path to latest.pt / best.pt to continue from.")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)

    data = p.add_argument_group("data")
    data.add_argument("--synthetic", action="store_true", default=None,
                      help="Use the 32-pair offline demo data.")
    for name in ["src-tok", "tgt-tok", "train-src", "train-tgt", "val-src", "val-tgt",
                 "test-src", "test-tgt"]:
        data.add_argument(f"--{name}", default=None)
    for name in ["max-train-samples", "max-val-samples", "max-test-samples"]:
        data.add_argument(f"--{name}", type=int, default=None)

    # None = "use the PDF baseline value from the config dataclass".
    hp = p.add_argument_group("hyperparameters (default = PDF baseline)")
    hp.add_argument("--epochs", type=int, default=None)
    hp.add_argument("--batch-size", type=int, default=None)
    hp.add_argument("--lr", type=float, default=None)
    hp.add_argument("--max-len", type=int, default=None)
    hp.add_argument("--hidden-size", type=int, default=None)
    hp.add_argument("--dropout", type=float, default=None,
                    help="hidden_dropout_prob (transformer) or lstm_dropout (rnn)")
    hp.add_argument("--intermediate-size", type=int, default=None)
    hp.add_argument("--heads", type=int, default=None)
    hp.add_argument("--enc-layers", type=int, default=None)
    hp.add_argument("--dec-layers", type=int, default=None)
    hp.add_argument("--embed-size", type=int, default=None)
    hp.add_argument("--num-layers", type=int, default=None)
    hp.add_argument("--bidirectional", dest="bidirectional", action="store_true", default=None)
    hp.add_argument("--no-bidirectional", dest="bidirectional", action="store_false", default=None)

    tr = p.add_argument_group("training")
    tr.add_argument("--teacher-forcing", type=float, default=1.0,
                    help="RNN only: probability of feeding the gold previous token.")
    tr.add_argument("--clip", type=float, default=1.0, help="Max gradient norm (0 = off).")
    tr.add_argument("--scheduler", choices=["none", "plateau"], default="none")
    tr.add_argument("--early-stopping", type=int, default=0,
                    help="Stop after N epochs without val improvement (0 = off).")

    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
