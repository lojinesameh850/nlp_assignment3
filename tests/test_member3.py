"""Unit tests for Member 3 (Sections 8-10): decoding, BLEU, visualization.

Run with:
    python -m pytest tests/test_member3.py -v
"""

import math
import os
import tempfile
import unittest

import torch

from src.config import RNNConfig, TransformerConfig
from src.decode import (
    beam_search_decode, detokenize, greedy_decode, length_penalty_fn, normalize_text,
)
from src.evaluate import corpus_bleu, sentence_bleu
from src.rnn import RNNSeq2Seq
from src.transformer import TransformerSeq2Seq


def tiny_models():
    torch.manual_seed(3)
    t_cfg = TransformerConfig(src_vocab_size=30, tgt_vocab_size=30, hidden_size=16, intermediate_size=32,
                              num_attention_heads=4, num_encoder_layers=2, num_decoder_layers=2,
                              max_sequence_length=12, hidden_dropout_prob=0.0)
    r_cfg = RNNConfig(src_vocab_size=30, tgt_vocab_size=30, embed_size=16, hidden_size=24,
                      lstm_dropout=0.0, max_sequence_length=12)
    return {"transformer": TransformerSeq2Seq(t_cfg).eval(), "rnn": RNNSeq2Seq(r_cfg).eval()}


class TestBLEU(unittest.TestCase):
    def test_exact_match_and_disjoint(self):
        self.assertAlmostEqual(corpus_bleu(["a b c d e"], ["a b c d e"])["bleu"], 100.0, places=6)
        self.assertEqual(corpus_bleu(["x y z w"], ["a b c d"])["bleu"], 0.0)

    def test_brevity_penalty(self):
        r = corpus_bleu(["a b c d"], ["a b c d e f"])
        self.assertAlmostEqual(r["brevity_penalty"], math.exp(1 - 6 / 4), places=6)
        self.assertAlmostEqual(r["bleu"], 100 * math.exp(-0.5), places=4)

    def test_clipping_and_smoothing(self):
        r = corpus_bleu(["the the the the"], ["the cat"])
        self.assertAlmostEqual(r["precisions"][0], 25.0)  # only 1 of 4 "the" is credited
        self.assertEqual(sentence_bleu("the cat", "the cat"), 100.0)  # smoothing: short exact match
        self.assertGreater(sentence_bleu("a b c d", "a b c e"), 0.0)

    def test_corpus_is_not_mean_of_sentences(self):
        hyps, refs = ["a b c d", "x"], ["a b c d", "a b c d"]
        self.assertNotAlmostEqual(
            corpus_bleu(hyps, refs)["bleu"], (sentence_bleu(hyps[0], refs[0]) + sentence_bleu(hyps[1], refs[1])) / 2)


class TestDecoding(unittest.TestCase):
    def test_beam1_equals_greedy_and_beam_not_worse(self):
        src = torch.tensor([[1, 5, 6, 7, 2]])
        for name, model in tiny_models().items():
            g = greedy_decode(model, src)
            b1 = beam_search_decode(model, src, beam_size=1, length_penalty=0.0)
            self.assertEqual(g.ids, b1.ids, name)
            self.assertAlmostEqual(g.log_prob, b1.log_prob, places=4)
            for k in (3, 5):
                bk = beam_search_decode(model, src, beam_size=k, length_penalty=0.0)
                self.assertGreaterEqual(bk.log_prob, g.log_prob - 1e-4, f"{name} k={k}")

    def test_attention_shapes_and_normalisation(self):
        src = torch.tensor([[1, 5, 6, 7, 2]])
        for name, model in tiny_models().items():
            for res in (greedy_decode(model, src), beam_search_decode(model, src, beam_size=3)):
                if not res.ids:
                    continue
                self.assertEqual(res.attention.shape, (len(res.ids), 5))
                self.assertTrue(torch.allclose(res.attention.sum(-1), torch.ones(len(res.ids)), atol=1e-4))
                heads = 4 if name == "transformer" else 1
                self.assertEqual(res.attention_heads.shape, (len(res.ids), heads, 5))

    def test_max_len_respected(self):
        src = torch.tensor([[1, 5, 6, 2]])
        for model in tiny_models().values():
            self.assertLessEqual(len(beam_search_decode(model, src, beam_size=3, max_len=4).ids), 4)

    def test_length_penalty_formula(self):
        self.assertEqual(length_penalty_fn(7, 0.0), 1.0)
        self.assertAlmostEqual(length_penalty_fn(7, 1.0), 2.0)


class TestText(unittest.TestCase):
    def test_normalize_and_detokenize(self):
        self.assertEqual(normalize_text("Où est l'été, Françoise ?"), "ou est l ete francoise ?")
        self.assertEqual(normalize_text("Je suis fier de toi."), "je suis fier de toi .")
        self.assertEqual(detokenize("\u2581i \u2581m \u2581pie ces"), "i m pieces")


class TestVisualize(unittest.TestCase):
    def test_heatmaps_and_curves_are_written(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib missing")
        from src.data import SimpleDemoTokenizer
        from src.visualize import model_figures, plot_training_curves
        tok = SimpleDemoTokenizer(["a b c d e f g h"]).as_adapter()
        cfg_kwargs = dict(src_vocab_size=tok.vocab_size, tgt_vocab_size=tok.vocab_size)
        models = {
            "t": TransformerSeq2Seq(TransformerConfig(hidden_size=16, intermediate_size=32, num_attention_heads=4,
                                                      max_sequence_length=12, **cfg_kwargs)).eval(),
            "r": RNNSeq2Seq(RNNConfig(embed_size=8, hidden_size=12, max_sequence_length=12, **cfg_kwargs)).eval(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for key, model in models.items():
                paths = model_figures(model, [1, 5, 6, 7, 2], [5, 6], tok, tok, tmp, key, dpi=60)
                self.assertEqual(len(paths), 1 if key == "r" else 6)
                self.assertTrue(all(os.path.getsize(p) > 0 for p in paths))
            hist = [{"epoch": 1, "train_loss": 3.0, "val_loss": 3.2, "train_ppl": 20.0, "val_ppl": 24.0},
                    {"epoch": 2, "train_loss": 2.0, "val_loss": 2.5, "train_ppl": 7.4, "val_ppl": 12.2}]
            self.assertTrue(os.path.getsize(plot_training_curves({"run": hist}, os.path.join(tmp, "c.png"), 60)) > 0)


if __name__ == "__main__":
    unittest.main()
