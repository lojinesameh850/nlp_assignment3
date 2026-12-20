"""Reproducible hyperparameter experiments around the PDF baselines (Section 10 — Member 3).

Every run = one `src.train` run (fixed seed) + test BLEU of its best.pt. Results go to
<output-dir>/<run>/result.json (finished runs are skipped on re-run unless --force), then
are merged into <summary-dir>/experiments_summary.csv and experiments_summary.md.

    python -m src.experiments --output-dir outputs/experiments \
        --src-tok data/tokenizer_fr --tgt-tok data/tokenizer_en \
        --train-src data/train.jsonl --val-src data/validation.jsonl --test-src data/test.jsonl
    python -m src.experiments --synthetic --epochs 3 --only rnn      # quick offline check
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
from src.evaluate import evaluate_model


@dataclass
class Experiment:
    name: str
    model: str
    group: str
    description: str
    flags: List[str] = field(default_factory=list)  # extra `src.train` CLI flags


def _exp(model, group, tag, desc, *flags):
    return Experiment(f"{model[0]}_{group}_{tag}" if group != "baseline" else f"{model[0]}_baseline",
                      model, group, desc, list(flags))


# Controlled one-factor-at-a-time changes around the PDF baselines.
EXPERIMENTS: List[Experiment] = [
    _exp("transformer", "baseline", "", "PDF baseline (d=32, 4 heads, 3+3 layers, drop 0.1, lr 1e-3)"),
    _exp("transformer", "hidden", "64", "hidden_size 64 (ffn 256)", "--hidden-size", "64"),
    _exp("transformer", "hidden", "128", "hidden_size 128 (ffn 512)", "--hidden-size", "128"),
    _exp("transformer", "heads", "8", "8 attention heads", "--heads", "8"),
    _exp("transformer", "layers", "2", "2 encoder + 2 decoder layers", "--enc-layers", "2", "--dec-layers", "2"),
    _exp("transformer", "layers", "4", "4 encoder + 4 decoder layers", "--enc-layers", "4", "--dec-layers", "4"),
    _exp("transformer", "dropout", "0.0", "hidden dropout 0.0", "--dropout", "0.0"),
    _exp("transformer", "dropout", "0.2", "hidden dropout 0.2", "--dropout", "0.2"),
    _exp("transformer", "lr", "5e-4", "learning rate 5e-4", "--lr", "5e-4"),
    _exp("transformer", "lr", "2e-3", "learning rate 2e-3", "--lr", "2e-3"),
    _exp("transformer", "maxlen", "16", "max_sequence_length 16", "--max-len", "16"),
    _exp("transformer", "maxlen", "48", "max_sequence_length 48", "--max-len", "48"),
    _exp("rnn", "baseline", "", "PDF baseline (emb 256, hidden 512, bi, 1 layer, drop 0.3, lr 1e-3)"),
    _exp("rnn", "embed", "128", "embed_size 128", "--embed-size", "128"),
    _exp("rnn", "hidden", "256", "hidden_size 256", "--hidden-size", "256"),
    _exp("rnn", "layers", "2", "2 LSTM layers", "--num-layers", "2"),
    _exp("rnn", "dropout", "0.1", "lstm_dropout 0.1", "--dropout", "0.1"),
    _exp("rnn", "dropout", "0.5", "lstm_dropout 0.5", "--dropout", "0.5"),
    _exp("rnn", "bidir", "off", "unidirectional encoder", "--no-bidirectional"),
    _exp("rnn", "lr", "5e-4", "learning rate 5e-4", "--lr", "5e-4"),
    _exp("rnn", "lr", "2e-3", "learning rate 2e-3", "--lr", "2e-3"),
]

DATA_FLAGS = ["src_tok", "tgt_tok", "train_src", "train_tgt", "val_src", "val_tgt",
              "test_src", "test_tgt", "max_train_samples", "max_val_samples", "max_test_samples"]


def _data_argv(args) -> List[str]:
    if args.synthetic:
        return ["--synthetic"]
    argv: List[str] = []
    for key in DATA_FLAGS:
        value = getattr(args, key)
        if value is not None:
            argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv


def _load_eval_resources(args):
    from src.data import build_synthetic_demo_data, load_bpe_tokenizer, load_parallel_pairs
    if args.synthetic:
        _, s, t, pairs = build_synthetic_demo_data()
        return s, t, list(pairs)
    if not (args.src_tok and args.tgt_tok and args.test_src):
        raise SystemExit("Need --src-tok --tgt-tok --test-src (or --synthetic).")
    return (load_bpe_tokenizer(args.src_tok), load_bpe_tokenizer(args.tgt_tok),
            load_parallel_pairs(args.test_src, args.test_tgt, max_samples=args.max_test_samples))


def run_experiment(exp: Experiment, args, resources, out_root: str) -> Dict[str, Any]:
    out_dir = os.path.join(out_root, exp.name)
    result_path = os.path.join(out_dir, "result.json")
    if os.path.exists(result_path) and not args.force:
        print(f"[skip] {exp.name} (result.json exists)")
        with open(result_path, "r", encoding="utf-8") as f:
            return json.load(f)

    argv = ["--model", exp.model, "--output-dir", out_dir, "--seed", str(args.seed)]
    if args.epochs is not None:
        argv += ["--epochs", str(args.epochs)]
    argv += _data_argv(args) + exp.flags
    print(f"\n=== {exp.name}: {exp.description} ===")
    history = train_module.train(train_module.parse_args(argv))

    best = min(history, key=lambda h: h["val_loss"])
    model, info = build_model_from_checkpoint(os.path.join(out_dir, "best.pt"), torch.device("cpu"))
    src_tok, tgt_tok, pairs = resources
    greedy = evaluate_model(model, src_tok, tgt_tok, pairs, 1, max_samples=args.eval_samples)
    beam = evaluate_model(model, src_tok, tgt_tok, pairs, args.beam_size, args.length_penalty,
                          max_samples=args.eval_samples)
    result = {
        "name": exp.name, "model": exp.model, "group": exp.group, "description": exp.description,
        "params": model.count_parameters(),
        "best_epoch": best["epoch"], "best_val_loss": best["val_loss"], "best_val_ppl": best["val_ppl"],
        "test_bleu_greedy": round(greedy["corpus_bleu"], 3),
        "test_bleu_beam": round(beam["corpus_bleu"], 3),
        "beam_size": args.beam_size,
        "train_time_sec": round(sum(h["time_sec"] for h in history), 1),
        "epochs_run": len(history), "seed": args.seed, "output_dir": out_dir,
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


COLUMNS = ["name", "model", "group", "description", "params", "best_epoch", "best_val_loss",
           "best_val_ppl", "test_bleu_greedy", "test_bleu_beam", "beam_size", "train_time_sec",
           "epochs_run", "seed", "output_dir"]


def write_summary(results: List[Dict[str, Any]], summary_dir: str) -> None:
    os.makedirs(summary_dir, exist_ok=True)
    with open(os.path.join(summary_dir, "experiments_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    lines = ["# Hyperparameter experiments", ""]
    for model in ("transformer", "rnn"):
        rows = [r for r in results if r["model"] == model]
        if not rows:
            continue
        base = next((r for r in rows if r["group"] == "baseline"), None)
        best = max(rows, key=lambda r: (r["test_bleu_beam"], -r["best_val_loss"]))
        lines += [f"## {model}", "",
                  "| run | change | params | best val loss | val ppl | BLEU greedy | BLEU beam | time (s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            mark = " **(best)**" if r is best else ""
            lines.append(f"| {r['name']}{mark} | {r['description']} | {r['params']:,} | "
                         f"{r['best_val_loss']:.4f} | {r['best_val_ppl']:.2f} | "
                         f"{r['test_bleu_greedy']:.2f} | {r['test_bleu_beam']:.2f} | {r['train_time_sec']:.0f} |")
        lines.append("")
        if base is best:
            lines.append(f"**Choice:** the PDF baseline is already the best run "
                         f"(BLEU {best['test_bleu_beam']:.2f}); no change beat it under this budget.")
        else:
            lines.append(f"**Choice:** `{best['name']}` ({best['description']}) - test BLEU "
                         f"{best['test_bleu_beam']:.2f} vs {base['test_bleu_beam']:.2f} for the baseline"
                         if base else f"**Choice:** `{best['name']}` - test BLEU {best['test_bleu_beam']:.2f}")
            lines[-1] += f", val loss {best['best_val_loss']:.4f}" + (
                f" vs {base['best_val_loss']:.4f}." if base else ".")
        lines.append("")
    with open(os.path.join(summary_dir, "experiments_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    p = argparse.ArgumentParser(description="Hyperparameter experiment runner.")
    p.add_argument("--output-dir", default="outputs/experiments")
    p.add_argument("--summary-dir", default="outputs")
    p.add_argument("--only", choices=["transformer", "rnn"], default=None)
    p.add_argument("--group", default=None, help="Run only this group (e.g. lr, dropout, baseline).")
    p.add_argument("--epochs", type=int, default=None, help="Override max epochs (default: PDF 10).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--beam-size", type=int, default=3)
    p.add_argument("--length-penalty", type=float, default=0.6)
    p.add_argument("--eval-samples", type=int, default=None, help="Limit test sentences scored.")
    p.add_argument("--force", action="store_true", help="Re-run experiments that already have results.")
    p.add_argument("--synthetic", action="store_true")
    for key in DATA_FLAGS:
        p.add_argument(f"--{key.replace('_', '-')}", dest=key, default=None,
                       type=int if key.startswith("max_") else str)
    args = p.parse_args(argv)

    selected = [e for e in EXPERIMENTS
                if (not args.only or e.model == args.only)
                and (not args.group or e.group in (args.group, "baseline"))]
    resources = _load_eval_resources(args)
    results = [run_experiment(e, args, resources, args.output_dir) for e in selected]
    write_summary(results, args.summary_dir)
    print(f"\nWrote {os.path.join(args.summary_dir, 'experiments_summary.csv')} and .md")
    return results


if __name__ == "__main__":
    main()
