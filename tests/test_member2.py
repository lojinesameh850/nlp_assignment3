"""Unit tests for Member 2 (Sections 4-7): RNN seq2seq, training, checkpoints.

Run with:
    python -m pytest tests/test_member2.py -v
"""

import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn

from src.checkpoint import build_model_from_checkpoint, load_checkpoint, save_checkpoint
from src.config import RNNConfig, TransformerConfig
from src.data import build_synthetic_demo_data
from src.rnn import AdditiveAttention, BiLSTMEncoder, RNNSeq2Seq
from src.train import main as train_main
from src.transformer import TransformerSeq2Seq


def small_rnn_config(num_layers=1, bidirectional=True, dropout=0.0, vocab=20) -> RNNConfig:
    return RNNConfig(
        src_vocab_size=vocab, tgt_vocab_size=vocab, embed_size=16, hidden_size=24,
        num_layers=num_layers, encoder_bidirectional=bidirectional, lstm_dropout=dropout,
    )


class TestBiLSTMEncoder(unittest.TestCase):
    def test_shapes_for_layers_and_directions(self):
        src = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 2, 0, 0]])
        for layers in (1, 2):
            for bidir in (True, False):
                enc = BiLSTMEncoder(20, 16, 24, num_layers=layers, bidirectional=bidir, dropout=0.0)
                out, (h0, c0) = enc(src)
                self.assertEqual(out.shape, (2, 5, 24 * (2 if bidir else 1)))
                self.assertEqual(h0.shape, (layers, 2, 24))
                self.assertEqual(c0.shape, (layers, 2, 24))

    def test_trailing_padding_does_not_change_results(self):
        torch.manual_seed(0)
        enc = BiLSTMEncoder(20, 16, 24, num_layers=2, bidirectional=True, dropout=0.0).eval()
        short = torch.tensor([[1, 5, 6, 2]])
        padded = torch.tensor([[1, 5, 6, 2, 0, 0, 0]])
        out_s, (h_s, c_s) = enc(short)
        out_p, (h_p, c_p) = enc(padded)
        self.assertTrue(torch.allclose(out_s, out_p[:, :4], atol=1e-6))
        self.assertTrue(torch.all(out_p[:, 4:] == 0))  # padded positions are zeros
        self.assertTrue(torch.allclose(h_s, h_p, atol=1e-6))
        self.assertTrue(torch.allclose(c_s, c_p, atol=1e-6))


class TestAdditiveAttention(unittest.TestCase):
    def test_masking_normalisation_and_manual_reference(self):
        torch.manual_seed(0)
        attn = AdditiveAttention(query_size=6, key_size=8, attn_size=5)
        query = torch.randn(2, 6)
        enc = torch.randn(2, 4, 8)
        mask = torch.tensor([[True, True, True, False], [True, True, False, False]])

        context, weights = attn(query, enc, mask)
        self.assertEqual(context.shape, (2, 8))
        self.assertEqual(weights.shape, (2, 4))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2), atol=1e-6))
        self.assertTrue(torch.all(weights[~mask] == 0.0))

        # Scalar loop reference: e_i = v^T tanh(W1 h_i + W2 s)
        for b in range(2):
            scores = []
            for i in range(4):
                e = attn.v(torch.tanh(attn.W1(enc[b, i]) + attn.W2(query[b])))
                scores.append(e.item() if mask[b, i] else float("-inf"))
            ref_w = torch.softmax(torch.tensor(scores), dim=0)
            ref_ctx = (ref_w.unsqueeze(1) * enc[b]).sum(0)
            self.assertTrue(torch.allclose(weights[b], ref_w, atol=1e-6))
            self.assertTrue(torch.allclose(context[b], ref_ctx, atol=1e-5))

    def test_cached_keys_give_same_result(self):
        attn = AdditiveAttention(6, 8, 5)
        query, enc = torch.randn(3, 6), torch.randn(3, 7, 8)
        c1, w1 = attn(query, enc)
        c2, w2 = attn(query, enc, projected_keys=attn.project_keys(enc))
        self.assertTrue(torch.equal(c1, c2) and torch.equal(w1, w2))


class TestRNNSeq2Seq(unittest.TestCase):
    def setUp(self):
        self.src = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 2, 0, 0]])
        self.tgt_in = torch.tensor([[1, 9, 10, 11], [1, 12, 2, 0]])

    def test_forward_shapes_layers_and_teacher_forcing(self):
        for layers in (1, 2):
            model = RNNSeq2Seq(small_rnn_config(num_layers=layers, dropout=0.3))
            for ratio in (0.0, 0.5, 1.0):
                logits, attn = model(self.src, self.tgt_in, teacher_forcing_ratio=ratio,
                                     return_attentions=True)
                self.assertEqual(logits.shape, (2, 4, 20))
                self.assertEqual(attn.shape, (2, 4, 5))
                logits.sum().backward()
            self.assertTrue(torch.all(attn[1, :, 3:] == 0.0))  # PAD source tokens ignored

    def test_output_layer_uses_hidden_context_and_embedding(self):
        model = RNNSeq2Seq(small_rnn_config())
        # h (24) + context (2 * 24) + embedding (16)
        self.assertEqual(model.decoder.output_projection.in_features, 24 + 48 + 16)
        self.assertEqual(model.decoder.lstm.input_size, 16 + 48)
        self.assertFalse(model.decoder.lstm.bidirectional)
        self.assertTrue(model.encoder.lstm.bidirectional)

    def test_decode_step_matches_teacher_forced_forward(self):
        torch.manual_seed(0)
        model = RNNSeq2Seq(small_rnn_config(num_layers=2)).eval()
        full_logits = model(self.src, self.tgt_in)
        enc_out, state, mask = model.encode(self.src)
        for t in range(self.tgt_in.size(1)):
            step_logits, state, _ = model.decode_step(self.tgt_in[:, t], state, enc_out, mask)
            self.assertTrue(torch.allclose(step_logits, full_logits[:, t], atol=1e-5))

    def test_overfits_tiny_synthetic_batch(self):
        torch.manual_seed(42)
        loader, src_tok, tgt_tok, _ = build_synthetic_demo_data(batch_size=8, max_sequence_length=16)
        batch = next(iter(loader))
        cfg = RNNConfig(src_vocab_size=src_tok.vocab_size, tgt_vocab_size=tgt_tok.vocab_size,
                        embed_size=32, hidden_size=64, lstm_dropout=0.0)
        model = RNNSeq2Seq(cfg)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        crit = nn.CrossEntropyLoss(ignore_index=tgt_tok.pad_id)
        losses = []
        for _ in range(60):
            opt.zero_grad()
            logits = model(batch.src, batch.tgt_in, src_lengths=batch.src_lengths)
            loss = crit(logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0] * 0.1)


class TestCheckpointing(unittest.TestCase):
    def test_save_load_restores_exact_predictions_for_both_models(self):
        src = torch.tensor([[1, 5, 6, 2]])
        tgt_in = torch.tensor([[1, 7, 8]])
        models = [
            (RNNSeq2Seq, small_rnn_config()),
            (TransformerSeq2Seq, TransformerConfig(src_vocab_size=20, tgt_vocab_size=20,
                                                   max_sequence_length=8)),
        ]
        for cls, cfg in models:
            model = cls(cfg).eval()
            opt = torch.optim.Adam(model.parameters())
            expected = model(src, tgt_in)
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "ckpt.pt")
                save_checkpoint(path, model, opt, epoch=3, best_val_loss=1.5, config=cfg,
                                metadata={"note": "x"})
                rebuilt, info = build_model_from_checkpoint(path)
                self.assertIsInstance(rebuilt, cls)
                self.assertEqual(info["epoch"], 3)
                self.assertTrue(torch.equal(rebuilt(src, tgt_in), expected))

                fresh = cls(cfg)
                meta = load_checkpoint(path, fresh, torch.optim.Adam(fresh.parameters()))
                self.assertEqual(meta["best_val_loss"], 1.5)
                self.assertTrue(torch.equal(fresh.eval()(src, tgt_in), expected))
            if cls is TransformerSeq2Seq:  # weight tying survives the reload
                self.assertIs(rebuilt.output_projection.weight,
                              rebuilt.decoder_embedding.token_embedding.weight)

    def test_train_cli_and_resume_both_models(self):
        for model_name in ("rnn", "transformer"):
            with tempfile.TemporaryDirectory() as tmp:
                common = ["--synthetic", "--output-dir", tmp, "--batch-size", "16"]
                if model_name == "rnn":
                    common += ["--hidden-size", "32", "--embed-size", "16"]
                hist = train_main(["--model", model_name, "--epochs", "2"] + common)
                self.assertEqual([h["epoch"] for h in hist], [1, 2])
                for name in ("latest.pt", "best.pt", "history.json"):
                    self.assertTrue(os.path.exists(os.path.join(tmp, name)))

                hist = train_main(["--resume", os.path.join(tmp, "latest.pt"), "--epochs", "3"])
                self.assertEqual([h["epoch"] for h in hist], [1, 2, 3])
                with open(os.path.join(tmp, "history.json")) as f:
                    self.assertEqual(len(json.load(f)), 3)


class TestDecoding(unittest.TestCase):
    def test_metaspace_markers_are_removed(self):
        from run_member2_demo import detokenize
        self.assertEqual(detokenize("\u2581i \u2581m \u2581pie ces \u2581."), "i m pieces .")
        self.assertEqual(detokenize("already clean text"), "already clean text")

    @unittest.skipUnless(os.path.isdir("data/tokenizer_en"), "course tokenizers not downloaded")
    def test_real_tokenizer_round_trip(self):
        from run_member2_demo import detokenize
        from src.data import load_bpe_tokenizer
        tok = load_bpe_tokenizer("data/tokenizer_en")
        text = "i m going to take my car ."
        ids = [tok.bos_id] + tok.encode(text) + [tok.eos_id, tok.pad_id]
        self.assertEqual(detokenize(tok.decode(ids)), text)


if __name__ == "__main__":
    unittest.main()
