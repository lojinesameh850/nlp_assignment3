"""Live French -> English translation for the discussion (Note 9 — Member 3).

    # interactive REPL, both models side by side
    python translate_live.py --transformer-ckpt checkpoints/transformer_base/best.pt \
        --rnn-ckpt checkpoints/rnn_base/best.pt --beam-size 3 --compare
    # one sentence + attention heatmap
    python translate_live.py --transformer-ckpt checkpoints/transformer_base/best.pt \
        --text "bonjour comment allez vous ?" --beam-size 3 --save-attn outputs/figures/live_attn.png
"""

import argparse
import os
import time
from typing import Dict, Optional, Sequence

import torch

from src.checkpoint import build_model_from_checkpoint
from src.decode import translate_text
from src.evaluate import load_resources
from src.visualize import clean_labels, plot_translation_attention


def load_models(args) -> Dict[str, dict]:
    device = torch.device(args.device)
    bundles = {}
    for name, path in [("Transformer", args.transformer_ckpt), ("RNN", args.rnn_ckpt)]:
        if not path:
            continue
        t0 = time.time()
        model, info = build_model_from_checkpoint(path, device)
        src_tok, tgt_tok, _ = load_resources(info, args.src_tok, args.tgt_tok)
        bundles[name] = {"model": model, "src_tok": src_tok, "tgt_tok": tgt_tok}
        print(f"Loaded {name} from {path} (epoch {info['epoch']}, "
              f"{model.count_parameters():,} params) in {time.time() - t0:.1f}s")
    return bundles


def _attn_path(base: str, name: str, many: bool) -> str:
    if not many:
        return base
    stem, ext = os.path.splitext(base)
    return f"{stem}_{name.lower()}{ext or '.png'}"


def translate_and_show(bundles: Dict[str, dict], text: str, args) -> None:
    print(f"\nFR : {text}")
    for name, b in bundles.items():
        greedy = translate_text(b["model"], text, b["src_tok"], b["tgt_tok"], 1,
                                normalize=not args.no_normalize)
        beam = translate_text(b["model"], text, b["src_tok"], b["tgt_tok"], args.beam_size,
                              args.length_penalty, normalize=not args.no_normalize)
        print(f"[{name}]")
        print(f"  greedy  : {greedy.text}   ({greedy.latency_ms:.1f} ms)")
        print(f"  beam k={args.beam_size}: {beam.text}   ({beam.latency_ms:.1f} ms, "
              f"log-prob {beam.result.log_prob:.2f})")
        print(f"  source subwords : {' '.join(clean_labels(beam.src_tokens))}")
        print(f"  output subwords : {' '.join(clean_labels(beam.out_tokens))}")
        if args.save_attn and beam.result.attention is not None:
            path = _attn_path(args.save_attn, name, len(bundles) > 1)
            plot_translation_attention(beam.result.attention, beam.src_tokens, beam.out_tokens,
                                       path, f"{name} attention (beam {args.beam_size})")
            print(f"  attention heatmap saved to {path}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Live FR->EN translation with Transformer and/or RNN.")
    p.add_argument("--transformer-ckpt")
    p.add_argument("--rnn-ckpt")
    p.add_argument("--text", default=None, help="Translate one sentence and exit.")
    p.add_argument("--compare", action="store_true", help="Require and show both models side by side.")
    p.add_argument("--beam-size", type=int, default=3)
    p.add_argument("--length-penalty", type=float, default=0.6)
    p.add_argument("--save-attn", default=None, help="PNG path for the attention heatmap.")
    p.add_argument("--no-normalize", action="store_true",
                   help="Do not lowercase / strip accents / separate punctuation first.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--src-tok", default=None)
    p.add_argument("--tgt-tok", default=None)
    args = p.parse_args(argv)

    bundles = load_models(args)
    if not bundles:
        raise SystemExit("Give --transformer-ckpt and/or --rnn-ckpt.")
    if args.compare and len(bundles) < 2:
        raise SystemExit("--compare needs both --transformer-ckpt and --rnn-ckpt.")

    if args.text:
        translate_and_show(bundles, args.text, args)
        return
    print("Type a French sentence (empty line or 'quit' to exit).")
    while True:
        try:
            text = input("\nFR> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text or text.lower() in {"quit", "exit"}:
            break
        translate_and_show(bundles, text, args)


if __name__ == "__main__":
    main()
