# Member 3 Code Explanation (Sections 8, 9, 10)

| Section | File | What it does |
|---|---|---|
| S8 | `src/decode.py` | Greedy + beam search for both models through `encode()` / `decode_step()`; attention capture |
| S9 | `src/evaluate.py` | From-scratch BLEU, greedy-vs-beam evaluation, qualitative table |
| S9 | `translate_live.py` | Live REPL / one-shot / side-by-side comparison, optional attention PNG |
| S10 | `src/visualize.py` | Transformer + RNN attention heatmaps, training curves |
| S10 | `src/experiments.py` | One-factor-at-a-time sweeps, CSV + markdown summary |
| Check | `tests/test_member3.py` | BLEU, decoding, text helpers, figure tests |

## S8 decoding
* A small adapter ("stepper") hides the only difference between the models: the Transformer re-runs the decoder on the whole prefix `(n, t)`; the RNN feeds the last token plus its `(h, c)` state. One greedy and one beam implementation serve both.
* **Beam search:** score = sum of token log-probs. Each step expands every active hypothesis over the vocabulary, keeps the `beam_size` best pairs; EOS pairs go to `finished` and are never expanded (so active beams can shrink). RNN states are re-ordered with `index_select` on the parents.
* **Length normalisation (GNMT):** `score = logp / ((5+len)/6)^alpha`, default alpha 0.6. Without it beam search favours short outputs, since each token adds a negative log-prob. alpha 0 = raw log-prob.
* **Stopping:** best finished score >= best active score, no active beams, or `max_len`. With alpha 0 this is exact, so beam >= greedy in log-prob; with alpha > 0 it is the usual heuristic. `beam_size=1` equals greedy.
* `max_len` defaults to `max_sequence_length - 1` (what training ever produced; also keeps learned positions in range).
* **Attention:** the Transformer returns the last query row of the last decoder layer's cross-attention (`(T, H, S)`, plus head average); the RNN returns additive weights `(T, 1, S)`.

## S9 evaluation
* BLEU: clipped 1-4-gram precision, geometric mean, brevity penalty `exp(1 - r/c)` when `c < r`. Corpus BLEU sums counts over the corpus first. Sentence BLEU uses add-one smoothing for n >= 2.
* `evaluate.py` rebuilds both models from checkpoints, reads tokenizers/test paths from checkpoint metadata (override with flags), writes `eval_results.json`, `*_samples.md`, `*_translations.jsonl`.
* `translate_live.py` normalises typed French (lowercase, strip accents, apostrophes -> space, space before `. ? !`) to match the training data; `--no-normalize` turns that off.

## S10
* `visualize.py` re-runs the model teacher-forced on `[BOS] + output` so every map has a clean shape. The decoder self-attention map shows the zero upper triangle.
* `experiments.py` changes one factor at a time around the PDF baselines, skips finished runs (`result.json`), and picks the best run per model by test BLEU then val loss.

## Commands
```bash
python -m unittest tests.test_member3 -v
python -m src.evaluate --transformer-ckpt checkpoints/transformer_base/best.pt --rnn-ckpt checkpoints/rnn_base/best.pt --beam-sizes 1 3 5 --output outputs/eval_results.json
python -m src.visualize --transformer-ckpt checkpoints/transformer_base/best.pt --rnn-ckpt checkpoints/rnn_base/best.pt --sentence "le chat dort sur le lit ." --output-dir outputs/figures --history transformer=checkpoints/transformer_base/history.json rnn=checkpoints/rnn_base/history.json
python -m src.experiments --output-dir outputs/experiments --src-tok data/tokenizer_fr --tgt-tok data/tokenizer_en --train-src <train file> --val-src data/validation.jsonl --test-src data/test.jsonl
python translate_live.py --transformer-ckpt checkpoints/transformer_base/best.pt --rnn-ckpt checkpoints/rnn_base/best.pt --beam-size 3 --compare
```
