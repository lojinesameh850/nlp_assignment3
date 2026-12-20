"""Transformer hyperparameter experiments (Lab 3 PDF — Part 1).

Tests one-factor-at-a-time variations around the baseline Transformer
configuration from Page 2 of the Lab 3 PDF:
    hidden_size=32, intermediate_size=32*4 (128), num_attention_heads=4,
    num_encoder_layers=3, num_decoder_layers=3, max_sequence_length=32,
    hidden_dropout_prob=0.1, batch_size=32, learning_rate=1e-3, max_epochs=10

Compares runs strictly on training loss, validation loss, validation perplexity,
train-val gap, and parameter count (no beam search / BLEU / test-set selection —
those belong to Note 6 after both models are complete).

Example:
    .venv/bin/python -m src.transformer.experiments \
        --src-tok data/tokenizer_fr --tgt-tok data/tokenizer_en \
        --train-src data/train.jsonl --val-src data/validation.jsonl --test-src data/test.jsonl
"""

import argparse
import csv
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch

from src import train as train_module
from src.checkpoint import build_model_from_checkpoint


@dataclass
class TransformerExperiment:
    """One controlled variation relative to the PDF baseline Transformer."""

    name: str
    group: str
    description: str
    flags: List[str] = field(default_factory=list)


TRANSFORMER_EXPERIMENTS: List[TransformerExperiment] = [
    TransformerExperiment(
        "t_baseline",
        "baseline",
        "PDF baseline (d=32, ff=128, heads=4, enc=3, dec=3, max_len=32, drop=0.1, bs=32, lr=1e-3, epochs=10)",
    ),
    TransformerExperiment(
        "t_hidden_64",
        "hidden_size",
        "hidden_size=64, intermediate_size=256 (4x)",
        ["--hidden-size", "64"],
    ),
    TransformerExperiment(
        "t_hidden_128",
        "hidden_size",
        "hidden_size=128, intermediate_size=512 (4x)",
        ["--hidden-size", "128"],
    ),
    TransformerExperiment(
        "t_heads_8",
        "num_attention_heads",
        "num_attention_heads=8 (head_dim=4)",
        ["--heads", "8"],
    ),
    TransformerExperiment(
        "t_layers_2",
        "num_layers",
        "num_encoder_layers=2, num_decoder_layers=2",
        ["--enc-layers", "2", "--dec-layers", "2"],
    ),
    TransformerExperiment(
        "t_layers_4",
        "num_layers",
        "num_encoder_layers=4, num_decoder_layers=4",
        ["--enc-layers", "4", "--dec-layers", "4"],
    ),
    TransformerExperiment(
        "t_dropout_0.0",
        "hidden_dropout_prob",
        "hidden_dropout_prob=0.0",
        ["--dropout", "0.0"],
    ),
    TransformerExperiment(
        "t_dropout_0.2",
        "hidden_dropout_prob",
        "hidden_dropout_prob=0.2",
        ["--dropout", "0.2"],
    ),
    TransformerExperiment(
        "t_lr_5e-4",
        "learning_rate",
        "learning_rate=5e-4",
        ["--lr", "5e-4"],
    ),
    TransformerExperiment(
        "t_lr_2e-3",
        "learning_rate",
        "learning_rate=2e-3",
        ["--lr", "2e-3"],
    ),
    TransformerExperiment(
        "t_maxlen_16",
        "max_sequence_length",
        "max_sequence_length=16",
        ["--max-len", "16"],
    ),
    TransformerExperiment(
        "t_maxlen_48",
        "max_sequence_length",
        "max_sequence_length=48",
        ["--max-len", "48"],
    ),
]


CSV_COLUMNS = [
    "name",
    "group",
    "description",
    "params",
    "best_epoch",
    "train_loss_at_best",
    "best_val_loss",
    "best_val_ppl",
    "val_train_gap_last",
    "train_time_sec",
    "epochs_run",
    "seed",
    "output_dir",
]


def _data_flags(args: argparse.Namespace) -> List[str]:
    flags: List[str] = []
    for attr in [
        "src_tok",
        "tgt_tok",
        "train_src",
        "train_tgt",
        "val_src",
        "val_tgt",
        "test_src",
        "test_tgt",
    ]:
        val = getattr(args, attr)
        if val is not None:
            flags += [f"--{attr.replace('_', '-')}", str(val)]
    return flags


def _summarize_history(
    exp: TransformerExperiment,
    history: List[Dict[str, Any]],
    params: int,
    seed: int,
    out_dir: str,
) -> Dict[str, Any]:
    best = min(history, key=lambda h: h["val_loss"])
    last = history[-1]
    return {
        "name": exp.name,
        "group": exp.group,
        "description": exp.description,
        "params": params,
        "best_epoch": best["epoch"],
        "train_loss_at_best": round(best["train_loss"], 4),
        "best_val_loss": round(best["val_loss"], 4),
        "best_val_ppl": round(best["val_ppl"], 2),
        "val_train_gap_last": round(last["val_loss"] - last["train_loss"], 4),
        "train_time_sec": round(sum(h["time_sec"] for h in history), 1),
        "epochs_run": len(history),
        "seed": seed,
        "output_dir": out_dir,
    }


def run_one(exp: TransformerExperiment, args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = os.path.join(args.output_dir, exp.name)
    history_path = os.path.join(out_dir, "history.json")
    ckpt_path = os.path.join(out_dir, "best.pt")
    result_path = os.path.join(out_dir, "result.json")

    if os.path.exists(history_path) and os.path.exists(ckpt_path) and not args.force:
        print(f"[skip] {exp.name} (reusing saved history.json and best.pt)")
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        model, _ = build_model_from_checkpoint(ckpt_path, torch.device("cpu"))
        result = _summarize_history(exp, history, model.count_parameters(), args.seed, out_dir)
    else:
        argv = [
            "--model",
            "transformer",
            "--output-dir",
            out_dir,
            "--seed",
            str(args.seed),
            "--epochs",
            str(args.epochs),
        ] + _data_flags(args) + exp.flags

        print(f"\n=== {exp.name}: {exp.description} ===")
        history = train_module.train(train_module.parse_args(argv))
        model, _ = build_model_from_checkpoint(ckpt_path, torch.device("cpu"))
        result = _summarize_history(exp, history, model.count_parameters(), args.seed, out_dir)

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def write_summary(results: List[Dict[str, Any]], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    base = next((r for r in results if r["group"] == "baseline"), None)
    best = min(results, key=lambda r: (r["best_val_loss"], r["params"]))

    lines = [
        "# Transformer Hyperparameter Experiment Summary",
        "",
        "Compared strictly on validation loss, validation perplexity, train-val gap, and parameter count.",
        "",
        "| Run | Parameter Change | Params | Best Ep | Train @ Best | Best Val Loss | Val PPL | Gap @ Last Ep | Train Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        mark = " **(best)**" if r is best else ""
        lines.append(
            f"| `{r['name']}`{mark} | {r['description']} | {r['params']:,} | "
            f"{r['best_epoch']} | {r['train_loss_at_best']:.4f} | "
            f"{r['best_val_loss']:.4f} | {r['best_val_ppl']:.2f} | "
            f"{r['val_train_gap_last']:+.4f} | {r['train_time_sec']:.0f} |"
        )
    lines.append("")
    if base is not None and best is not base:
        lines.append(
            f"**Lowest validation loss:** `{best['name']}` — val loss "
            f"**{best['best_val_loss']:.4f}** (ppl **{best['best_val_ppl']:.2f}**) vs "
            f"**{base['best_val_loss']:.4f}** (ppl **{base['best_val_ppl']:.2f}**) baseline."
        )
    elif base is not None:
        lines.append(
            f"**Lowest validation loss:** PDF baseline (`{base['name']}`) — val loss "
            f"**{base['best_val_loss']:.4f}** (ppl **{base['best_val_ppl']:.2f}**)."
        )
    lines.append("")

    md_path = os.path.join(output_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {csv_path} and {md_path}")


def main(argv: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    parser = argparse.ArgumentParser(description="Run PDF Part 1 Transformer experiments.")
    parser.add_argument("--output-dir", default="outputs/transformer_experiments")
    parser.add_argument("--src-tok", default="data/tokenizer_fr")
    parser.add_argument("--tgt-tok", default="data/tokenizer_en")
    parser.add_argument("--train-src", default="data/train.jsonl")
    parser.add_argument("--train-tgt", default=None)
    parser.add_argument("--val-src", default="data/validation.jsonl")
    parser.add_argument("--val-tgt", default=None)
    parser.add_argument("--test-src", default="data/test.jsonl")
    parser.add_argument("--test-tgt", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--group", default=None, help="Run only one parameter group plus baseline.")
    parser.add_argument("--force", action="store_true", help="Re-run even if saved artifacts exist.")
    args = parser.parse_args(argv)

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    selected = [
        exp
        for exp in TRANSFORMER_EXPERIMENTS
        if not args.group or exp.group in (args.group, "baseline")
    ]
    results = [run_one(exp, args) for exp in selected]
    write_summary(results, args.output_dir)
    return results


if __name__ == "__main__":
    main()
