"""Standalone live demo & smoke test for Member 1 (Sections 1, 2, 3).

Runs immediately right now using synthetic French->English data (`--synthetic`)
OR with the real downloaded course dataset & BPE tokenizers.

Examples:
    # Offline smoke test (no Drive download needed)
    .venv/bin/python run_member1_demo.py --synthetic --epochs 60

    # Live interactive typing after quick synthetic fit
    .venv/bin/python run_member1_demo.py --synthetic --epochs 80 --interactive

    # Real course data & BPE tokenizers (once placed in data/)
    .venv/bin/python run_member1_demo.py \
        --src-tok data/tokenizer_fr --tgt-tok data/tokenizer_en \
        --train-src data/train.fr --train-tgt data/train.en \
        --max-train-samples 200 --epochs 3
"""

import argparse
import math
import time

import torch
import torch.nn as nn

from src.config import TransformerConfig
from src.data import (
    TokenizerAdapter,
    TranslationDataset,
    build_synthetic_demo_data,
    compute_dataset_stats,
    encode_with_bounds,
    load_bpe_tokenizer,
    load_parallel_pairs,
    make_collate_fn,
)
from src.transformer import TransformerSeq2Seq
from torch.utils.data import DataLoader


@torch.no_grad()
def greedy_translate(
    model: TransformerSeq2Seq,
    src_text: str,
    src_tok: TokenizerAdapter,
    tgt_tok: TokenizerAdapter,
    max_len: int,
    device: torch.device,
) -> str:
    """Minimal greedy decoder exercising Member 1's `encode()` + `decode_step()` API.

    Note: Full beam search decoding belongs to Member 3 (Section 8 — `src/decode.py`).
    """
    model.eval()
    src_ids = encode_with_bounds(src_tok, src_text, max_len)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)

    memory, src_mask = model.encode(src_tensor)
    generated = torch.tensor([[tgt_tok.bos_id]], dtype=torch.long, device=device)

    for _ in range(max_len - 1):
        logits, _ = model.decode_step(generated, memory, src_mask)
        next_token = int(logits.argmax(dim=-1).item())
        generated = torch.cat(
            [generated, torch.tensor([[next_token]], dtype=torch.long, device=device)],
            dim=1,
        )
        if next_token == tgt_tok.eos_id:
            break

    return tgt_tok.decode(generated[0].tolist(), skip_special_tokens=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Member 1 live Transformer demo")
    parser.add_argument("--synthetic", action="store_true", help="Use tiny offline demo dataset.")
    parser.add_argument("--src-tok", type=str, default=None, help="Path to French BPE tokenizer.")
    parser.add_argument("--tgt-tok", type=str, default=None, help="Path to English BPE tokenizer.")
    parser.add_argument("--train-src", type=str, default=None, help="Train French file (or CSV/JSON).")
    parser.add_argument("--train-tgt", type=str, default=None, help="Train English file (for .txt pair).")
    parser.add_argument("--max-train-samples", type=int, default=200)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--enc-layers", type=int, default=3)
    parser.add_argument("--dec-layers", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interactive", action="store_true", help="Prompt for French text live.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 68)
    print("Lab 3 — Member 1 Live Verification (Data + Custom Transformer)")
    print(f"Device: {device}")
    print("=" * 68)

    if args.synthetic or not (args.src_tok and args.tgt_tok and args.train_src):
        if not args.synthetic:
            print("[INFO] Real data paths not provided — defaulting to --synthetic smoke mode.")
        loader, src_tok, tgt_tok, sample_pairs = build_synthetic_demo_data(
            batch_size=args.batch_size, max_sequence_length=args.max_len
        )
        print(f"[DATA] Loaded {len(sample_pairs)} synthetic French->English pairs (offline test).")
    else:
        src_tok = load_bpe_tokenizer(args.src_tok)
        tgt_tok = load_bpe_tokenizer(args.tgt_tok)
        sample_pairs = load_parallel_pairs(
            args.train_src, args.train_tgt, max_samples=args.max_train_samples
        )
        ds = TranslationDataset(sample_pairs, src_tok, tgt_tok, max_sequence_length=args.max_len)
        print(f"[DATA] Loaded {len(sample_pairs)} real pairs | stats: {compute_dataset_stats(ds)}")
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=make_collate_fn(src_tok.pad_id, tgt_tok.pad_id),
        )

    cfg = TransformerConfig(
        src_vocab_size=src_tok.vocab_size,
        tgt_vocab_size=tgt_tok.vocab_size,
        pad_id=src_tok.pad_id,
        tgt_pad_id=tgt_tok.pad_id,
        bos_id=src_tok.bos_id,
        eos_id=src_tok.eos_id,
        hidden_size=args.hidden_size,
        intermediate_size=args.hidden_size * 4,
        num_attention_heads=args.heads,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        max_sequence_length=args.max_len,
        hidden_dropout_prob=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_epochs=args.epochs,
        tie_weights=True,
    )

    model = TransformerSeq2Seq(cfg).to(device)
    tied = model.output_projection.weight is model.decoder_embedding.token_embedding.weight
    print(f"[MODEL] src_vocab={cfg.src_vocab_size}, tgt_vocab={cfg.tgt_vocab_size}")
    print(f"[MODEL] d={cfg.hidden_size}, ff={cfg.intermediate_size}, heads={cfg.num_attention_heads}, "
          f"enc={cfg.num_encoder_layers}, dec={cfg.num_decoder_layers}, max_len={cfg.max_sequence_length}")
    print(f"[MODEL] Trainable parameters: {model.count_parameters():,} | Weight tying active: {tied}")

    # One inspection forward pass showing attention tensor shapes
    first_batch = next(iter(loader)).to(device)
    logits, attns = model(first_batch.src, first_batch.tgt_in, return_attentions=True)
    print(
        f"[CHECK] logits={tuple(logits.shape)} | "
        f"enc_self={tuple(attns['encoder_self'][0].shape)} | "
        f"dec_self={tuple(attns['decoder_self'][0].shape)} | "
        f"cross={tuple(attns['cross'][0].shape)}"
    )

    # Quick smoke training loop (full trainer & checkpointing belong to Member 2 — S7)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_tok.pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    print(f"\n[TRAIN] Running {args.epochs} quick smoke epochs (lr={cfg.learning_rate})...")
    start = time.time()
    log_every = max(1, args.epochs // 8)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_batches = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out_logits = model(batch.src, batch.tgt_in)
            loss = criterion(
                out_logits.reshape(-1, out_logits.size(-1)),
                batch.tgt_out.reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            total_batches += 1

        avg_loss = total_loss / max(total_batches, 1)
        if epoch == 1 or epoch % log_every == 0 or epoch == args.epochs:
            ppl = math.exp(min(avg_loss, 20.0))
            print(f"  Epoch {epoch:3d}/{args.epochs} | loss={avg_loss:.4f} | ppl={ppl:.2f}")

    print(f"[TRAIN] Completed in {time.time() - start:.2f}s")

    print("\n[SAMPLE TRANSLATIONS via encode() + decode_step()]")
    for fr, en in sample_pairs[:5]:
        pred = greedy_translate(model, fr, src_tok, tgt_tok, cfg.max_sequence_length, device)
        print(f"  FR : {fr}")
        print(f"  REF: {en}")
        print(f"  PRD: {pred}\n")

    if args.interactive:
        print("[INTERACTIVE] Type a French sentence and press Enter (empty line or 'quit' to exit):")
        while True:
            try:
                user_text = input("FR> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text or user_text.lower() in {"quit", "exit"}:
                break
            pred = greedy_translate(model, user_text, src_tok, tgt_tok, cfg.max_sequence_length, device)
            print(f"EN> {pred}")


if __name__ == "__main__":
    main()
