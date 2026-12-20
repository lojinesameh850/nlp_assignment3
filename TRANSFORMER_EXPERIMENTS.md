# Transformer Hyperparameter Experiments & Justification (Lab 3 — Part 1)

This document fulfills the Lab 3 PDF Part 1 requirement (p. 2):
> *"Model Parameters: The following parameters define the baseline Transformer configuration. You must experiment with different values and justify your choices."*

Everything is kept strictly within Part 1: runs are compared using **training loss, validation loss, validation perplexity, train–val gap, and parameter count** (no beam search, no BLEU, and no test-set model selection — those belong to Note 6 after both architectures are implemented).

Runner: [src/transformer/experiments.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/transformer/experiments.py) ([src/experiments.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/experiments.py) is untouched).

---

## 1. Setup & Dataset Facts

- **Splits:** `data/train.jsonl` (8,701 pairs), `data/validation.jsonl` (485 pairs)
- **BPE Tokenizers:** `data/tokenizer_fr` and `data/tokenizer_en` (`vocab_size = 3,200` each; `pad_id=3`, `bos_id=1`, `eos_id=2`, `unk_id=0`)
- **Sequence lengths (including `<s>` and `</s>`):**
  - Train: min `5`, avg `8.99` (FR) / `8.24` (EN), max **`18` (FR) / `16` (EN)**
  - Validation: min `4/6`, avg `8.62/8.08`, max **`16/13`**
- **Protocol:** One-factor-at-a-time variations around the PDF baseline (`seed=42`, `batch_size=32`, `max_epochs=10`, Adam optimizer, gradient clip `1.0`, `CrossEntropyLoss(ignore_index=3)`).

**PDF Baseline (`t_baseline`):** `hidden_size=32`, `intermediate_size=128 (4×)`, `num_attention_heads=4`, `num_encoder_layers=3`, `num_decoder_layers=3`, `max_sequence_length=32`, `hidden_dropout_prob=0.1`, `batch_size=32`, `learning_rate=1e-3`, `max_epochs=10`.

---

## 2. Results

| Run | Parameter Change | Params | Best Ep | Train @ Best | Best Val Loss | Val PPL | Gap @ Ep 10 (`val - train`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `t_baseline` | PDF baseline | 295,936 | 10 | 1.3239 | 1.5835 | 4.87 | +0.2596 |
| `t_hidden_64` | `hidden_size=64` (`ff=256`) | 763,904 | 10 | 0.7544 | 1.3045 | 3.69 | +0.5501 |
| `t_hidden_128` **(best)** | `hidden_size=128` (`ff=512`) | 2,215,936 | 9 | 0.6913 | **1.3014** | **3.67** | +0.7429 |
| `t_heads_8` | `num_attention_heads=8` (`d_k=4`) | 295,936 | 10 | 1.3288 | 1.6161 | 5.03 | +0.2874 |
| `t_layers_2` | `enc=2, dec=2` layers | 266,240 | 10 | 1.1571 | 1.4937 | 4.45 | +0.3366 |
| `t_layers_4` | `enc=4, dec=4` layers | 325,632 | 10 | 1.4652 | 1.6851 | 5.39 | +0.2199 |
| `t_dropout_0.0` | `hidden_dropout_prob=0.0` | 295,936 | 10 | 1.0130 | 1.5414 | 4.67 | +0.5284 |
| `t_dropout_0.2` | `hidden_dropout_prob=0.2` | 295,936 | 10 | 1.5460 | 1.7150 | 5.56 | +0.1690 |
| `t_lr_5e-4` | `learning_rate=5e-4` | 295,936 | 10 | 1.8807 | 1.9724 | 7.19 | +0.0917 |
| `t_lr_2e-3` | `learning_rate=2e-3` | 295,936 | 10 | 0.9391 | 1.4602 | 4.31 | +0.5211 |
| `t_maxlen_16` | `max_sequence_length=16` | 294,912 | 10 | 1.2652 | 1.5566 | 4.74 | +0.2914 |
| `t_maxlen_48` | `max_sequence_length=48` | 296,960 | 10 | 1.3031 | 1.5906 | 4.91 | +0.2875 |

Artifacts:
- [outputs/transformer_experiments/summary.csv](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/outputs/transformer_experiments/summary.csv) & [summary.md](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/outputs/transformer_experiments/summary.md)
- [outputs/transformer_experiments/transformer_val_curves.png](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/outputs/transformer_experiments/transformer_val_curves.png)

---

## 3. Key Conclusions & Observations

- **Width gives the biggest gain, with diminishing returns:** `hidden_size=64` drops val loss from `1.5835 → 1.3045` (`ppl 4.87 → 3.69`). Doubling again to `128` barely moves best val loss (`1.3014`) while tripling params (`764k → 2.22M`), peaking at epoch 9 and overfitting by epoch 10 (gap `+0.7429`).
- **4 heads > 8 heads at `d=32`:** `t_heads_8` (`d_k=4`) slightly hurts val loss (`1.6161` vs `1.5835`) with zero param benefit — 4 dimensions per head is too narrow.
- **Shallower stacks train better here:** `2+2` layers (`1.4937`) beats `3+3` (`1.5835`) and `4+4` (`1.6851`). Deeper Post-LN stacks optimize slower without LR warmup over 10 epochs.
- **Learning rate strongly governs convergence:** `2e-3` drops val loss to `1.4602` (`ppl 4.31`), while `5e-4` heavily underfits (`1.9724`, `ppl 7.19`).
- **Dropout reflects capacity:** At `d=32`, the model underfits, so `0.2` hurts (`1.7150`) and `0.0` helps (`1.5414`). For wider models (`d=64/128`, gap `+0.55` to `+0.74`), keeping `0.1` helps curb overfitting.
- **`max_sequence_length=32` is the sweet spot:** Train max is 18 tokens and val max is 16, so `16` risks truncating the longest training pairs while `48` adds unused positional embeddings with no gain (`1.5906` vs `1.5835`).

---

## 4. Parameter-by-Parameter Justification

### A. `hidden_size` & `intermediate_size = 4 × hidden_size`
- `32 → 64`: val loss drops **`1.5835 → 1.3045`** (`ppl 4.87 → 3.69`, still improving at epoch 10).
- `64 → 128`: best val loss **`1.3014`** (`ppl 3.67`) at **epoch 9**, then **rises to `1.3322` at epoch 10** (`train 0.5893`, gap **`+0.7429`**) with **2.9× more parameters** (`763k → 2.22M`).
- **Choice:** `d=32` severely bottlenecks representation capacity across a 3,200-token vocabulary. **`hidden_size=64` (`intermediate_size=256`)** offers essentially the same best validation loss as `d=128` (`1.3045` vs `1.3014`) with 2.9× fewer parameters and less overfitting.

### B. `num_attention_heads`
- `4 heads` (`d_k=8`): val loss **`1.5835`** (`ppl 4.87`).
- `8 heads` (`d_k=4`): val loss `1.6161` (`ppl 5.03`).
- **Choice:** Keep **`num_attention_heads=4`**. Splitting `d=32` into 8 heads leaves only 4 dimensions per head, which hurts attention expressiveness without changing parameter count.

### C. `num_encoder_layers` & `num_decoder_layers`
- `2 + 2` (`266k` params): val loss **`1.4937`** (`ppl 4.45`).
- `3 + 3` (`296k` params): val loss `1.5835` (`ppl 4.87`).
- `4 + 4` (`326k` params): val loss `1.6851` (`ppl 5.39`).
- **Choice:** **`2` encoder + `2` decoder layers**. With Post-LN residuals (matching the PDF diagram) and constant Adam LR without warmup, shallower stacks optimize faster and generalize better over 10 epochs on 8,701 short sentences.

### D. `hidden_dropout_prob`
- `0.0`: val loss **`1.5414`** (`ppl 4.67`), gap `+0.5284`.
- `0.1` (baseline): val loss `1.5835` (`ppl 4.87`), gap `+0.2596`.
- `0.2`: val loss `1.7150` (`ppl 5.56`), gap `+0.1690`.
- **Choice:** At `d=32`, the model underfits, so `0.2` slows learning significantly. For wider models (like `d=64`/`128`, where the train–val gap grows to `+0.55`–`+0.74`), keep **`hidden_dropout_prob=0.1`** to control overfitting.

### E. `learning_rate`
- `5e-4`: val loss `1.9724` (`ppl 7.19`) — undertrained after 10 epochs.
- `1e-3` (baseline): val loss `1.5835` (`ppl 4.87`).
- `2e-3`: val loss **`1.4602`** (`ppl 4.31`).
- **Choice:** **`learning_rate=2e-3`** converges substantially faster within the 10-epoch budget at zero extra compute cost (`5e-4` is too slow).

### F. `max_sequence_length`
- `16`: val loss `1.5566` (`ppl 4.74`, `294,912` params).
- `32`: val loss `1.5835` (`ppl 4.87`, `295,936` params).
- `48`: val loss `1.5906` (`ppl 4.91`, `296,960` params).
- **Choice:** Keep **`max_sequence_length=32`**. All validation sentences are ≤ 16 tokens and all training sentences are ≤ 18 tokens: `16` truncates the longest training sentences (risking dropping `</s>`), while `48` adds unused learned positional embeddings with zero coverage gain.

---

## 5. Recommended Configuration

| Parameter | PDF Baseline | Recommended | Basis |
|---|---:|---:|---|
| `hidden_size` | 32 | **64** | Matches `d=128` val loss (`1.3045` vs `1.3014`) with 2.9× fewer params and no ep-10 overfitting |
| `intermediate_size` | 128 (`4×`) | **256** | Standard `4 × hidden_size` ratio |
| `num_attention_heads` | 4 | **4** | Avoids narrow `d_k=4` heads at `d=32`; healthy `d_k=16` at `d=64` |
| `num_encoder_layers` | 3 | **2** | Best Post-LN optimization & val loss (`1.4937` vs `1.5835` / `1.6851`) |
| `num_decoder_layers` | 3 | **2** | Same as encoder depth |
| `max_sequence_length` | 32 | **32** | Covers 100% of dataset (max 18 tokens) with headroom |
| `hidden_dropout_prob` | 0.1 | **0.1** | Controls overfitting once scaled up (`d=64` gap is `+0.55`) |
| `batch_size` | 32 | **32** | Kept at baseline (272 updates/epoch) |
| `learning_rate` | 1e-3 | **2e-3** | Fastest convergence in 10 epochs (`1.4602` vs `1.5835` / `1.9724`) |
| `max_epochs` | 10 | **10** | With `best.pt` checkpoint selection |

*Note: Each run used a single seed (`seed=42`) and varied one parameter at a time; small gaps (`±0.03` val loss, such as `t_maxlen_32` vs `t_maxlen_48` which receive identical inputs) reflect normal random-init variance, while the width, depth, learning-rate, and dropout effects are much larger.*
