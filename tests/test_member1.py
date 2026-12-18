"""Unit & compliance tests for Member 1 (Sections 1, 2, 3).

Run with:
    .venv/bin/python -m pytest tests/test_member1.py -v
"""

import ast
import csv
import json
import math
import os
import tempfile
import unittest

import torch
import torch.nn as nn

from src.config import RNNConfig, TransformerConfig
from src.data import (
    SimpleDemoTokenizer,
    TranslationDataset,
    build_synthetic_demo_data,
    create_causal_mask,
    create_decoder_mask,
    create_padding_mask,
    create_rnn_padding_mask,
    encode_with_bounds,
    load_parallel_pairs,
    make_collate_fn,
)
from src.transformer import (
    MultiHeadAttention,
    TransformerEmbedding,
    TransformerSeq2Seq,
)


def _reference_mha_loop(mha: MultiHeadAttention, q, k, v, mask=None):
    """Slow, crystal-clear Python loop reference for validating vectorized MHA."""
    bsz, l_q, _ = q.shape
    l_k = k.shape[1]
    proj_q = mha.w_q(q).view(bsz, l_q, mha.num_heads, mha.head_dim)
    proj_k = mha.w_k(k).view(bsz, l_k, mha.num_heads, mha.head_dim)
    proj_v = mha.w_v(v).view(bsz, l_k, mha.num_heads, mha.head_dim)

    out_heads = torch.zeros(bsz, l_q, mha.num_heads, mha.head_dim, dtype=q.dtype)
    weights = torch.zeros(bsz, mha.num_heads, l_q, l_k, dtype=q.dtype)

    for b in range(bsz):
        for h in range(mha.num_heads):
            qh = proj_q[b, :, h, :]  # (L_q, d_k)
            kh = proj_k[b, :, h, :]  # (L_k, d_k)
            vh = proj_v[b, :, h, :]  # (L_k, d_k)
            scores = (qh @ kh.T) / math.sqrt(mha.head_dim)
            if mask is not None:
                m = mask[b if mask.shape[0] > 1 else 0, 0]  # (1 or L_q, L_k)
                scores = scores.masked_fill(~m, -1e9)
            w = torch.softmax(scores, dim=-1)
            if mask is not None:
                m = mask[b if mask.shape[0] > 1 else 0, 0]
                w = w * m.to(w.dtype)
            weights[b, h] = w
            out_heads[b, :, h, :] = w @ vh

    merged = out_heads.contiguous().view(bsz, l_q, mha.hidden_size)
    return mha.w_o(merged), weights


class TestGuidelineCompliance(unittest.TestCase):
    """Static AST checks enforcing Notes 1 and 2 automatically."""

    def test_no_forbidden_attention_calls_in_transformer(self):
        root = os.path.join("src", "transformer")
        forbidden_names = {"MultiheadAttention", "scaled_dot_product_attention"}
        for fname in os.listdir(root):
            if not fname.endswith(".py"):
                continue
            path = os.path.join(root, fname)
            with open(path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                    self.fail(f"Forbidden call/attribute '{node.attr}' found in {path}")
                if isinstance(node, ast.Name) and node.id in forbidden_names:
                    self.fail(f"Forbidden identifier '{node.id}' found in {path}")

    def test_transformers_used_only_for_tokenization(self):
        allowed_imports = {"AutoTokenizer", "PreTrainedTokenizerFast"}
        for dirpath, _, filenames in os.walk("src"):
            for fname in filenames:
                if not fname.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fname)
                with open(path, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=path)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name == "transformers" or alias.name.startswith("transformers."):
                                self.fail(f"Broad import '{alias.name}' in {path}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if node.module == "transformers" or node.module.startswith("transformers."):
                            for alias in node.names:
                                if alias.name not in allowed_imports:
                                    self.fail(
                                        f"Non-tokenizer import '{alias.name}' from "
                                        f"'{node.module}' in {path}"
                                    )


class TestConfigAndData(unittest.TestCase):
    def test_baseline_configs_match_pdf(self):
        t_cfg = TransformerConfig()
        self.assertEqual(t_cfg.hidden_size, 32)
        self.assertEqual(t_cfg.intermediate_size, 128)
        self.assertEqual(t_cfg.num_attention_heads, 4)
        self.assertEqual(t_cfg.num_encoder_layers, 3)
        self.assertEqual(t_cfg.num_decoder_layers, 3)
        self.assertEqual(t_cfg.max_sequence_length, 32)
        self.assertAlmostEqual(t_cfg.hidden_dropout_prob, 0.1)
        self.assertEqual(t_cfg.batch_size, 32)
        self.assertAlmostEqual(t_cfg.learning_rate, 1e-3)
        self.assertEqual(t_cfg.max_epochs, 10)
        self.assertTrue(t_cfg.tie_weights)
        self.assertEqual(TransformerConfig.from_dict(t_cfg.to_dict()), t_cfg)

        r_cfg = RNNConfig()
        self.assertEqual(r_cfg.embed_size, 256)
        self.assertEqual(r_cfg.hidden_size, 512)
        self.assertTrue(r_cfg.encoder_bidirectional)
        self.assertEqual(r_cfg.num_layers, 1)
        self.assertAlmostEqual(r_cfg.lstm_dropout, 0.3)

    def test_invalid_config_raises(self):
        with self.assertRaises(ValueError):
            TransformerConfig(hidden_size=30, num_attention_heads=4)
        with self.assertRaises(ValueError):
            TransformerConfig(hidden_dropout_prob=1.0)

    def test_encode_with_bounds_and_collation(self):
        tok = SimpleDemoTokenizer(["un deux trois quatre cinq six"]).as_adapter()
        ids = encode_with_bounds(tok, "un deux trois quatre cinq six", max_sequence_length=5)
        self.assertEqual(len(ids), 5)
        self.assertEqual(ids[0], tok.bos_id)
        self.assertEqual(ids[-1], tok.eos_id)

        ds = TranslationDataset(
            [("un deux", "one two"), ("un deux trois quatre", "one two three")],
            tok,
            tok,
            max_sequence_length=10,
        )
        batch = make_collate_fn(tok.pad_id, tok.pad_id)([ds[0], ds[1]])
        self.assertEqual(batch.src.shape, (2, 6))
        self.assertEqual(batch.tgt.shape, (2, 5))
        self.assertTrue(torch.equal(batch.tgt_in, batch.tgt[:, :-1]))
        self.assertTrue(torch.equal(batch.tgt_out, batch.tgt[:, 1:]))
        self.assertEqual(batch.src_lengths.tolist(), [4, 6])

    def test_mask_builders(self):
        seq = torch.tensor([[1, 5, 2, 0, 0], [1, 6, 7, 8, 2]])
        pad_mask = create_padding_mask(seq, pad_id=0)
        self.assertEqual(pad_mask.shape, (2, 1, 1, 5))
        self.assertFalse(pad_mask[0, 0, 0, 3].item())
        self.assertTrue(pad_mask[0, 0, 0, 2].item())

        causal = create_causal_mask(4)
        self.assertEqual(causal.shape, (1, 1, 4, 4))
        self.assertFalse(causal[0, 0, 0, 1].item())
        self.assertTrue(causal[0, 0, 2, 2].item())

        dec_mask = create_decoder_mask(seq, pad_id=0)
        self.assertEqual(dec_mask.shape, (2, 1, 5, 5))
        # Cannot attend to future or pad
        self.assertFalse(dec_mask[0, 0, 1, 2].item())
        self.assertFalse(dec_mask[0, 0, 4, 3].item())
        self.assertTrue(dec_mask[1, 0, 4, 0].item())

        rnn_mask = create_rnn_padding_mask(seq, pad_id=0)
        self.assertEqual(rnn_mask.shape, (2, 5))
        self.assertEqual(rnn_mask[0].tolist(), [True, True, True, False, False])

    def test_parallel_file_loaders(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Text pair
            fr = os.path.join(tmp, "val.fr")
            en = os.path.join(tmp, "val.en")
            with open(fr, "w", encoding="utf-8") as f:
                f.write("bonjour\nmerci\n")
            with open(en, "w", encoding="utf-8") as f:
                f.write("hello\nthanks\n")
            self.assertEqual(load_parallel_pairs(fr, en), [("bonjour", "hello"), ("merci", "thanks")])

            # 2. CSV
            csv_path = os.path.join(tmp, "val.csv")
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["fr", "en"])
                w.writerow(["salut", "hi"])
            self.assertEqual(load_parallel_pairs(csv_path), [("salut", "hi")])

            # 3. JSONL
            jsonl_path = os.path.join(tmp, "val.jsonl")
            with open(jsonl_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"translation": {"fr": "oui", "en": "yes"}}) + "\n")
            self.assertEqual(load_parallel_pairs(jsonl_path), [("oui", "yes")])


class TestMultiHeadAttention(unittest.TestCase):
    def test_matches_scalar_reference_with_padding_and_causal_masks(self):
        torch.manual_seed(0)
        mha = MultiHeadAttention(hidden_size=16, num_attention_heads=4)
        q = torch.randn(2, 5, 16)
        k = torch.randn(2, 6, 16)
        v = torch.randn(2, 6, 16)

        src_mask = torch.tensor(
            [[True, True, True, True, False, False], [True, True, True, True, True, True]]
        ).unsqueeze(1).unsqueeze(2)
        out_vec, w_vec = mha(q, k, v, mask=src_mask)
        out_ref, w_ref = _reference_mha_loop(mha, q, k, v, mask=src_mask)

        self.assertTrue(torch.allclose(out_vec, out_ref, atol=1e-5))
        self.assertTrue(torch.allclose(w_vec, w_ref, atol=1e-5))
        self.assertTrue(torch.all(w_vec[0, :, :, 4:] == 0.0))
        self.assertTrue(torch.allclose(w_vec.sum(dim=-1), torch.ones_like(w_vec.sum(dim=-1)), atol=1e-5))

        # Causal self-attention check
        causal = create_causal_mask(5)
        _, w_causal = mha(q, q, q, mask=causal)
        upper = torch.triu(w_causal, diagonal=1)
        self.assertTrue(torch.all(upper == 0.0))

    def test_no_dropout_and_nan_safe_all_masked_row(self):
        mha = MultiHeadAttention(hidden_size=16, num_attention_heads=4)
        dropouts = [m for m in mha.modules() if isinstance(m, nn.Dropout)]
        self.assertEqual(len(dropouts), 0, "Part 1 Mod 2 forbids dropout on attention weights.")

        q = torch.randn(2, 3, 16, requires_grad=True)
        mask = torch.tensor([[[[True, True, True]]], [[[False, False, False]]]])
        out, w = mha(q, q, q, mask=mask)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.all(w[1] == 0.0))
        out.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())


class TestTransformerModel(unittest.TestCase):
    def _tiny_cfg(self, tie_weights: bool = True) -> TransformerConfig:
        return TransformerConfig(
            src_vocab_size=50,
            tgt_vocab_size=60,
            pad_id=0,
            bos_id=1,
            eos_id=2,
            hidden_size=32,
            intermediate_size=128,
            num_attention_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            max_sequence_length=16,
            hidden_dropout_prob=0.1,
            tie_weights=tie_weights,
        )

    def test_embedding_learned_pos_no_dropout_and_length_guard(self):
        emb = TransformerEmbedding(vocab_size=50, hidden_size=32, max_sequence_length=10, pad_id=0)
        dropouts = [m for m in emb.modules() if isinstance(m, nn.Dropout)]
        self.assertEqual(len(dropouts), 0, "Part 1 Mod 2 forbids dropout in embeddings.")
        self.assertTrue(emb.position_embedding.weight.requires_grad)

        ids = torch.tensor([[1, 5, 6, 2]])
        out = emb(ids)
        out.sum().backward()
        self.assertIsNotNone(emb.position_embedding.weight.grad)
        self.assertGreater(emb.position_embedding.weight.grad.abs().sum().item(), 0.0)

        with self.assertRaises(ValueError):
            emb(torch.zeros((1, 11), dtype=torch.long))

    def test_weight_tying_and_separate_embeddings(self):
        cfg_tied = self._tiny_cfg(tie_weights=True)
        cfg_untied = self._tiny_cfg(tie_weights=False)
        model_tied = TransformerSeq2Seq(cfg_tied)
        model_untied = TransformerSeq2Seq(cfg_untied)

        # Separate encoder & decoder embeddings
        self.assertIsNot(model_tied.encoder_embedding, model_tied.decoder_embedding)
        # Weight tying identity check
        self.assertIs(
            model_tied.output_projection.weight,
            model_tied.decoder_embedding.token_embedding.weight,
        )
        # Parameter count drops by exact embedding matrix size
        expected_saved = cfg_tied.tgt_vocab_size * cfg_tied.hidden_size
        self.assertEqual(
            model_untied.count_parameters() - model_tied.count_parameters(),
            expected_saved,
        )

    def test_forward_decode_step_and_attention_shapes(self):
        cfg = self._tiny_cfg()
        model = TransformerSeq2Seq(cfg)
        model.eval()

        src = torch.tensor([[1, 7, 8, 9, 2, 0], [1, 3, 4, 5, 6, 2]])
        tgt_in = torch.tensor([[1, 10, 11, 2, 0], [1, 12, 13, 14, 15]])

        logits, attns = model(src, tgt_in, return_attentions=True)
        self.assertEqual(logits.shape, (2, 5, cfg.tgt_vocab_size))
        self.assertEqual(len(attns["encoder_self"]), 3)
        self.assertEqual(len(attns["decoder_self"]), 3)
        self.assertEqual(len(attns["cross"]), 3)
        self.assertEqual(attns["encoder_self"][0].shape, (2, 4, 6, 6))
        self.assertEqual(attns["decoder_self"][0].shape, (2, 4, 5, 5))
        self.assertEqual(attns["cross"][0].shape, (2, 4, 5, 6))

        # decode_step matches last position of full forward
        memory, src_mask = model.encode(src)
        step_logits, cross = model.decode_step(tgt_in, memory, src_mask, return_attentions=True)
        self.assertTrue(torch.allclose(step_logits, logits[:, -1, :], atol=1e-5))
        self.assertEqual(len(cross), 3)

    def test_causal_and_padding_invariance(self):
        torch.manual_seed(7)
        cfg = self._tiny_cfg()
        model = TransformerSeq2Seq(cfg)
        model.eval()

        # Future target token change must not affect earlier logits.
        src = torch.tensor([[1, 4, 5, 2, 0]])
        tgt_a = torch.tensor([[1, 10, 11, 12, 13]])
        tgt_b = torch.tensor([[1, 10, 11, 44, 55]])
        logits_a = model(src, tgt_a)
        logits_b = model(src, tgt_b)
        self.assertTrue(torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-5))

        # Extra trailing padding in src must not affect encoded valid positions.
        src_short = torch.tensor([[1, 4, 5, 2]])
        src_padded = torch.tensor([[1, 4, 5, 2, 0, 0, 0]])
        mem_short, _ = model.encode(src_short)
        mem_padded, _ = model.encode(src_padded)
        self.assertTrue(torch.allclose(mem_short, mem_padded[:, :4, :], atol=1e-5))

    def test_overfit_tiny_synthetic_batch(self):
        torch.manual_seed(42)
        loader, src_tok, tgt_tok, _ = build_synthetic_demo_data(batch_size=8, max_sequence_length=16)
        batch = next(iter(loader))

        cfg = TransformerConfig(
            src_vocab_size=src_tok.vocab_size,
            tgt_vocab_size=tgt_tok.vocab_size,
            pad_id=src_tok.pad_id,
            tgt_pad_id=tgt_tok.pad_id,
            bos_id=src_tok.bos_id,
            eos_id=src_tok.eos_id,
            hidden_size=32,
            intermediate_size=128,
            num_attention_heads=4,
            num_encoder_layers=2,
            num_decoder_layers=2,
            max_sequence_length=16,
            hidden_dropout_prob=0.0,
        )
        model = TransformerSeq2Seq(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        criterion = nn.CrossEntropyLoss(ignore_index=tgt_tok.pad_id)

        initial_loss = None
        final_loss = None
        for step in range(80):
            optimizer.zero_grad()
            logits = model(batch.src, batch.tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))
            loss.backward()
            optimizer.step()
            if step == 0:
                initial_loss = loss.item()
            final_loss = loss.item()

        self.assertLess(final_loss, initial_loss * 0.25)


if __name__ == "__main__":
    unittest.main()
