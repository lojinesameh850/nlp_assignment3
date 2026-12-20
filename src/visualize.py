"""Attention heatmaps + training curves for both models (Section 10 — Member 3, Note 7).

Transformer: encoder self-attention, decoder causal self-attention (upper triangle must be
0), encoder-decoder cross-attention - each as a per-head grid and head-averaged.
RNN: additive-attention alignment (French subwords x generated English subwords).
All figures are labelled with the decoded BPE subwords.

    python -m src.visualize --transformer-ckpt checkpoints/transformer_base/best.pt \
        --rnn-ckpt checkpoints/rnn_base/best.pt --sentence "le chat dort sur le lit ." \
        --output-dir outputs/figures \
        --history transformer=checkpoints/transformer_base/history.json rnn=checkpoints/rnn_base/history.json
"""

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Sequence

import torch

from src.decode import METASPACE, is_rnn, translate_text


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def clean_labels(tokens: Sequence[str]) -> List[str]:
    """Drop the '▁' word-start marker for readability."""
    return [t.replace(METASPACE, "") or t for t in tokens]


def _to_numpy(m) -> "np.ndarray":
    return m.detach().cpu().float().numpy() if torch.is_tensor(m) else m


def plot_heatmap(matrix, x_labels, y_labels, title, path, xlabel="", ylabel="",
                 cmap="viridis", dpi=200) -> str:
    """One labelled heatmap: rows = y_labels, columns = x_labels."""
    plt = _plt()
    m = _to_numpy(matrix)
    fig, ax = plt.subplots(figsize=(max(4.0, 0.5 * len(x_labels) + 2), max(3.0, 0.45 * len(y_labels) + 1.5)))
    im = ax.imshow(m, cmap=cmap, aspect="auto", vmin=0.0, vmax=max(float(m.max()), 1e-9))
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=60, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_head_grid(heads, x_labels, y_labels, title, path, xlabel="", ylabel="",
                   cmap="viridis", dpi=200) -> str:
    """All heads of one layer: `heads` is (H, L_q, L_k)."""
    plt = _plt()
    h = _to_numpy(heads)
    n = h.shape[0]
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(cols * max(3.2, 0.35 * len(x_labels) + 1.5),
                                      rows * max(3.0, 0.3 * len(y_labels) + 1.5)))
    for i in range(rows * cols):
        ax = axes[i // cols][i % cols]
        if i >= n:
            ax.axis("off")
            continue
        im = ax.imshow(h[i], cmap=cmap, aspect="auto", vmin=0.0, vmax=max(float(h.max()), 1e-9))
        ax.set_title(f"head {i + 1}")
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=75, ha="right", fontsize=7)
        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels, fontsize=7)
        if i % cols == 0:
            ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
    fig.suptitle(title)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_translation_attention(attention, src_tokens, out_tokens, path, title="Attention") -> str:
    """Single alignment heatmap from DecodeResult.attention (T, S): rows = generated tokens."""
    return plot_heatmap(attention, clean_labels(src_tokens), clean_labels(out_tokens), title, path,
                        xlabel="source (French)", ylabel="generated (English)")


# ---------------------------------------------------------------------------
# Per-model figure sets
# ---------------------------------------------------------------------------

@torch.no_grad()
def _teacher_forced(model, src_ids: List[int], out_ids: List[int], bos_id: int, eos_id: int):
    """Re-run the model on [BOS]+output so every attention map has a clean (T+1)-row shape."""
    device = next(model.parameters()).device
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    tgt_in = torch.tensor([[bos_id] + out_ids], dtype=torch.long, device=device)
    model.eval()
    if is_rnn(model):
        lengths = torch.tensor([len(src_ids)], device=device)
        _, attn = model(src, tgt_in, src_lengths=lengths, teacher_forcing_ratio=1.0,
                        return_attentions=True)
        return attn[0]  # (T+1, S)
    _, attn = model(src, tgt_in, return_attentions=True)
    return attn


def model_figures(model, src_ids, out_ids, src_tok, tgt_tok, out_dir, prefix, layer: int = -1,
                  dpi: int = 200) -> List[str]:
    cfg = model.config
    src_labels = clean_labels(src_tok.convert_ids_to_tokens(src_ids))
    in_labels = clean_labels(tgt_tok.convert_ids_to_tokens([cfg.bos_id] + out_ids))
    out_labels = clean_labels(tgt_tok.convert_ids_to_tokens(out_ids + [cfg.eos_id]))
    attn = _teacher_forced(model, src_ids, out_ids, cfg.bos_id, cfg.eos_id)
    P = lambda name: os.path.join(out_dir, f"{prefix}_{name}.png")
    paths: List[str] = []

    if is_rnn(model):
        paths.append(plot_heatmap(attn, src_labels, out_labels, "RNN additive attention", P("additive"),
                                  "source (French)", "generated (English)", dpi=dpi))
        return paths

    sets = [
        ("encoder_self", "Encoder self-attention", src_labels, src_labels, "source", "source"),
        ("decoder_self", "Decoder causal self-attention", in_labels, in_labels, "decoder input", "decoder input"),
        ("cross", "Encoder-decoder cross-attention", src_labels, out_labels, "source (French)", "generated (English)"),
    ]
    for key, title, xl, yl, xname, yname in sets:
        layer_attn = attn[key][layer][0]  # (H, L_q, L_k)
        tag = f"layer {layer % len(attn[key]) + 1}"
        paths.append(plot_head_grid(layer_attn, xl, yl, f"{title} - {tag}, per head",
                                    P(f"{key}_heads"), xname, yname, dpi=dpi))
        paths.append(plot_heatmap(layer_attn.mean(0), xl, yl, f"{title} - {tag}, head average",
                                  P(f"{key}_avg"), xname, yname, dpi=dpi))
    return paths


def visualize_translation(model, text, src_tok, tgt_tok, out_dir, prefix, beam_size=3,
                          length_penalty=0.6, normalize=True, layer=-1) -> Dict[str, object]:
    out = translate_text(model, text, src_tok, tgt_tok, beam_size, length_penalty, normalize)
    paths = model_figures(model, out.src_ids, out.result.ids, src_tok, tgt_tok, out_dir, prefix, layer)
    return {"translation": out.text, "figures": paths}


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def load_history(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves(histories: Dict[str, List[dict]], path: str, dpi: int = 200) -> str:
    """Train (solid) / validation (dashed) loss and perplexity for every labelled run."""
    plt = _plt()
    fig, (ax_loss, ax_ppl) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (label, hist) in enumerate(histories.items()):
        color = f"C{i}"
        ep = [h["epoch"] for h in hist]
        ax_loss.plot(ep, [h["train_loss"] for h in hist], color=color, label=f"{label} train")
        ax_loss.plot(ep, [h["val_loss"] for h in hist], color=color, ls="--", label=f"{label} val")
        ax_ppl.plot(ep, [h["train_ppl"] for h in hist], color=color, label=f"{label} train")
        ax_ppl.plot(ep, [h["val_ppl"] for h in hist], color=color, ls="--", label=f"{label} val")
    ax_loss.set(title="Cross-entropy loss", xlabel="epoch", ylabel="loss")
    ax_ppl.set(title="Perplexity", xlabel="epoch", ylabel="perplexity", yscale="log")
    for ax in (ax_loss, ax_ppl):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def main(argv: Optional[Sequence[str]] = None) -> None:
    from src.checkpoint import build_model_from_checkpoint
    from src.evaluate import load_resources

    p = argparse.ArgumentParser(description="Attention heatmaps and training curves.")
    p.add_argument("--transformer-ckpt")
    p.add_argument("--rnn-ckpt")
    p.add_argument("--sentence", default="je suis fier de toi .")
    p.add_argument("--output-dir", default="outputs/figures")
    p.add_argument("--beam-size", type=int, default=3)
    p.add_argument("--layer", type=int, default=-1, help="Transformer layer to plot (default last).")
    p.add_argument("--history", nargs="*", default=[], metavar="LABEL=history.json")
    p.add_argument("--device", default="cpu")
    for name in ["src-tok", "tgt-tok"]:
        p.add_argument(f"--{name}", default=None)
    args = p.parse_args(argv)

    for label, path in [("transformer", args.transformer_ckpt), ("rnn", args.rnn_ckpt)]:
        if not path:
            continue
        model, info = build_model_from_checkpoint(path, torch.device(args.device))
        src_tok, tgt_tok, _ = load_resources(info, args.src_tok, args.tgt_tok)
        res = visualize_translation(model, args.sentence, src_tok, tgt_tok, args.output_dir,
                                    label, args.beam_size, layer=args.layer)
        print(f"[{label}] {args.sentence!r} -> {res['translation']!r}")
        for fig in res["figures"]:
            print("   saved", fig)

    if args.history:
        hists = {}
        for item in args.history:
            label, _, path = item.partition("=")
            hists[label] = load_history(path)
        print("saved", plot_training_curves(hists, os.path.join(args.output_dir, "training_curves.png")))


if __name__ == "__main__":
    main()
