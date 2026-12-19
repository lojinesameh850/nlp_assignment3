"""Member 2 live check: load a checkpoint trained by `src.train` and translate with it.

Shows that the checkpoint rebuilds the right architecture by itself, and prints the
greedy translation + the additive-attention alignment of each generated token.
(Full beam search / BLEU / heatmaps are Member 3's sections.)

    python -m src.train --model rnn --synthetic --epochs 30 --output-dir checkpoints/rnn_demo
    python run_member2_demo.py --ckpt checkpoints/rnn_demo/best.pt
    python run_member2_demo.py --ckpt checkpoints/rnn_base/best.pt --eval-test
"""

import argparse
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.checkpoint import build_model_from_checkpoint
from src.data import (
    TranslationDataset,
    build_synthetic_demo_data,
    encode_with_bounds,
    load_bpe_tokenizer,
    load_parallel_pairs,
    make_collate_fn,
)
from src.train import perplexity, run_epoch


METASPACE = "\u2581"  # "▁": word-boundary marker used by the course BPE tokenizers


def detokenize(text: str) -> str:
    """Turn decoder output such as '▁i ▁m ▁pie ces' into 'i m pieces'.

    The provided tokenizers mark word starts with '▁' but define no decoder, so the
    decoded string keeps the markers and puts a space between every subword. Every
    space therefore comes from that join, and every '▁' is a real word boundary.
    Text without '▁' (e.g. from the synthetic demo tokenizer) is returned unchanged.
    """
    if METASPACE not in text:
        return text
    return text.replace(" ", "").replace(METASPACE, " ").strip()


@torch.no_grad()
def greedy_with_attention(model, src_ids, bos_id, eos_id, max_len):
    """Greedy decoding through the shared encode()/decode_step() contract (RNN model)."""
    src = torch.tensor([src_ids])
    enc_out, state, src_mask = model.encode(src)
    prev = torch.tensor([bos_id])
    out_ids, attn_rows = [], []
    for _ in range(max_len):
        logits, state, attn = model.decode_step(prev, state, enc_out, src_mask)
        prev = logits.argmax(dim=-1)
        if prev.item() == eos_id:
            break
        out_ids.append(prev.item())
        attn_rows.append(attn[0])
    return out_ids, attn_rows


def evaluate_test_set(model, cfg, src_tok, tgt_tok, pairs, output_path: str) -> None:
    """Score the model on every test pair and save each translation to a JSON Lines file.

    Reports the teacher-forced test loss / perplexity (same metric as training) and the
    greedy-decoding exact-match rate. BLEU with beam search is computed by the evaluation
    module; the saved file lets anyone inspect the individual translations.
    """
    dataset = TranslationDataset(pairs, src_tok, tgt_tok, cfg.max_sequence_length)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                        collate_fn=make_collate_fn(src_tok.pad_id, tgt_tok.pad_id))
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.tgt_pad_id)
    test_loss = run_epoch(model, loader, criterion, torch.device("cpu"))

    records, exact = [], 0
    for fr, en in pairs:
        src_ids = encode_with_bounds(src_tok, fr, cfg.max_sequence_length)
        out_ids, _ = greedy_with_attention(model, src_ids, cfg.bos_id, cfg.eos_id,
                                           cfg.max_sequence_length)
        prediction = detokenize(tgt_tok.decode(out_ids))
        correct = prediction == en.strip()
        exact += correct
        records.append({"fr": fr, "reference": en, "prediction": prediction, "exact": correct})

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nTest set: {len(pairs)} pairs")
    print(f"  loss {test_loss:.4f} | perplexity {perplexity(test_loss):.2f}")
    print(f"  exact match (greedy): {exact}/{len(pairs)} = {100 * exact / len(pairs):.1f}%")
    print(f"  all translations saved to {output_path}")
    print("\nSample mistakes:")
    for record in [r for r in records if not r["exact"]][:5]:
        print(f"  FR : {record['fr']}\n  REF: {record['reference']}\n  OUT: {record['prediction']}\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--eval-test", action="store_true",
                   help="Evaluate on the whole test split and save every translation.")
    p.add_argument("--output", default=None,
                   help="Where --eval-test writes translations (default: next to the checkpoint).")
    args = p.parse_args()

    model, info = build_model_from_checkpoint(args.ckpt)
    cfg, data_args = info["config"], info["metadata"].get("data_args", {})
    print(f"Loaded {info['model_type']} from epoch {info['epoch']} "
          f"(best val loss {info['best_val_loss']:.4f}, {model.count_parameters():,} params)")

    if data_args.get("synthetic"):
        _, src_tok, tgt_tok, pairs = build_synthetic_demo_data()
    else:
        src_tok = load_bpe_tokenizer(data_args["src_tok"])
        tgt_tok = load_bpe_tokenizer(data_args["tgt_tok"])
        pairs = load_parallel_pairs(data_args["test_src"], data_args.get("test_tgt"))

    if args.eval_test:
        output = args.output or os.path.join(os.path.dirname(args.ckpt), "test_translations.jsonl")
        evaluate_test_set(model, cfg, src_tok, tgt_tok, pairs, output)
        return

    def translate(text: str) -> None:
        src_ids = encode_with_bounds(src_tok, text, cfg.max_sequence_length)
        out_ids, attn = greedy_with_attention(model, src_ids, cfg.bos_id, cfg.eos_id,
                                              cfg.max_sequence_length)
        src_tokens = src_tok.convert_ids_to_tokens(src_ids)
        print(f"FR : {text}\nEN : {detokenize(tgt_tok.decode(out_ids))}")
        for tok, row in zip(tgt_tok.convert_ids_to_tokens(out_ids), attn):
            top = row.argmax().item()
            print(f"   {tok:>12s} <- attends most to '{src_tokens[top]}' ({row[top]:.2f})")

    for fr, en in pairs[:3]:
        translate(fr)
        print(f"REF: {en}\n")

    while args.interactive:
        text = input("FR> ").strip()
        if not text:
            break
        translate(text)


if __name__ == "__main__":
    main()
