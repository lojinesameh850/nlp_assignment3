# Lab 3 — Sequence-to-Sequence Models: 10-Section Team Plan

> **Course:** Alexandria University — CSE: NLP (Lab 3: Sequence-to-Sequence Models)
> **Task:** French → English Neural Machine Translation (NMT) using two architectures:
> 1. Encoder–Decoder **Transformer** (custom modifications)
> 2. **Bi-LSTM Encoder + Unidirectional LSTM Decoder** with **Additive (Bahdanau) Attention**
>
> **Team Size:** 3 Members | **Total Sections:** 10 (3 + 4 + 3)

---

## 1. Design Goals & Balance Summary

Every section represents a real, non-trivial implementation unit with clear inputs, outputs, and grading value. No member is limited to copying boilerplate, gluing files together, or only writing trivial wrappers.

| Member | Assigned Sections | Primary Ownership | Est. LOC | Est. Effort Weight | Core Algorithms Implemented From Scratch |
|---|---|---|---|---|---|
| **Member 1** | **S1, S2, S3** (3 sections) | Shared Data Pipeline + **Complete Part 1 (Transformer)** | ~650–780 | **10.0 / 30.5 (33%)** | BPE tokenization & masking pipeline, vectorized Multi-Head Attention, learned positional embeddings (no dropout), weight-tied encoder–decoder Transformer |
| **Member 2** | **S4, S5, S6, S7** (4 sections) | **Complete Part 2 (RNN Seq2Seq)** + **Training & Checkpointing** | ~630–760 | **10.5 / 30.5 (34%)** | Packed Bi-LSTM encoder & state-projection bridge, masked Additive (Bahdanau) Attention, step-by-step LSTM decoder with `[h, ctx, emb]` projection, shared training loop & checkpoint manager |
| **Member 3** | **S8, S9, S10** (3 sections) | **Decoding, Evaluation, Visualization, Experiments & Live Demo** | ~610–740 | **10.0 / 30.5 (33%)** | Beam Search decoding (with length penalty & attention capture), from-scratch BLEU metric, live interactive French→English CLI, attention heatmaps for both models, hyperparameter tuning suite |

> **Why 3 / 4 / 3 is equal:** Sections S4, S5, and S6 (RNN modules) are naturally smaller, single-file components (~100–180 LOC each), whereas S2 (vectorized MHA), S3 (full modular Transformer), S8 (beam search), S9 (BLEU + live CLI), and S10 (dual-model visualization + experiments) are larger/more complex. Grouping S4–S7 gives Member 2 virtually the same lines of code, algorithmic depth, and grading weight as Members 1 and 3.

---

## 2. Detailed 10-Section Breakdown

### Member 1 — Shared Data Pipeline & Complete Transformer Architecture

#### Section 1: Configuration, Data Pipeline, BPE Tokenization & Masks
- **Files:** `src/config.py`, `src/data.py`
- **Effort:** 3.0 | **PDF Mapping:** Dataset section, Baseline parameter tables (Parts 1 & 2), **Note 1**
- **Deliverables:**
  - `TransformerConfig` and `RNNConfig` dataclasses storing all PDF baseline hyperparameters (and enabling clean CLI/experiment overrides):
    - Transformer baseline: `hidden_size=32`, `intermediate_size=128`, `num_attention_heads=4`, `num_encoder_layers=3`, `num_decoder_layers=3`, `max_sequence_length=32`, `hidden_dropout_prob=0.1`, `batch_size=32`, `learning_rate=1e-3`, `max_epochs=10`.
    - RNN baseline: `embed_size=256`, `hidden_size=512`, `encoder_bidirectional=True`, `num_layers=1` (supports `2`), `lstm_dropout=0.3`, `batch_size=32`, `learning_rate=1e-3`, `max_epochs=10`.
  - BPE Tokenizer loader using `transformers` **exclusively for tokenization** (Note 1). Supports the provided French and English tokenizer files/folders from the course Drive link, automatically resolving `PAD`, `BOS`, `EOS`, and `UNK` token IDs.
  - Flexible parallel dataset loader supporting common split formats (`.csv`, `.tsv`, `.json`/`.jsonl`, parallel `.fr`/`.en` text files) for `train`, `validation`, and `test`.
  - `TranslationDataset` with truncation respecting `max_sequence_length` (preserving `BOS`/`EOS` tokens) and teacher-forcing shift helpers (`tgt_in = tgt[:, :-1]`, `tgt_out = tgt[:, 1:]`).
  - Dynamic padding `collate_fn` producing `(src, tgt, src_lengths, tgt_lengths)`.
  - Mask builders with one unified boolean convention (`True` = valid token, `False` = masked/padding/future):
    - `create_padding_mask(seq, pad_id)` → `(B, 1, 1, L)`
    - `create_causal_mask(size, device)` → `(1, 1, L, L)`
    - `create_decoder_mask(tgt, pad_id)` → `(B, 1, L, L)` (causal AND target padding)
    - `create_rnn_padding_mask(seq, pad_id)` → `(B, L)` (for Member 2's Additive Attention)
  - Helper to build a tiny in-memory synthetic French–English tokenizer & dataset for offline unit testing and sanity checks (never used as final training data).
- **Done when:** Tokenizing/batching real or synthetic data produces properly shifted, padded tensors and exact masks; zero `transformers` model classes imported anywhere.

#### Section 2: Vectorized Multi-Head Attention (From Scratch)
- **Files:** `src/transformer/attention.py`
- **Effort:** 3.5 | **PDF Mapping:** Part 1 (Multi-head Attention, Mod 2), **Note 2**, **Note 7**
- **Deliverables:**
  - `MultiHeadAttention(nn.Module)` implemented purely with basic PyTorch linear layers and tensor ops (`view`, `transpose`, `matmul`, `masked_fill`, `softmax`).
  - **Strictly forbidden** (verified by static check in tests): `nn.MultiheadAttention`, `F.scaled_dot_product_attention`.
  - Validates `hidden_size % num_attention_heads == 0` and computes `head_dim = hidden_size // num_attention_heads`.
  - Separate `W_q`, `W_k`, `W_v`, `W_o` linear projections.
  - Supports all three attention roles with one clean `forward(query, key, value, mask=None)` signature:
    1. Encoder self-attention (`Q=K=V=enc`, mask = source padding mask)
    2. Decoder causal self-attention (`Q=K=V=dec`, mask = causal & target padding mask)
    3. Encoder–decoder cross-attention (`Q=dec`, `K=V=enc`, mask = source padding mask)
  - Scaled dot-product scoring: `(Q @ K^T) / sqrt(head_dim)`.
  - **NaN-safe masking:** uses a large negative finite mask value (or `zeros` fallback for completely padded rows) so fully-masked query rows never produce `NaN` gradients during softmax.
  - **No dropout on attention weights** (strictly following Part 1 Modification 2).
  - Returns `(output, attn_weights)` where `attn_weights` has shape `(B, num_heads, L_q, L_k)` for Member 3's attention visualizations (Note 7).
- **Done when:** Output matches a reference scalar-loop implementation numerically to `1e-5`, padding positions receive exact `0.0` attention weight, causal mask blocks all future positions (`j > i`), all-masked rows produce finite outputs and gradients, and `need_weights`/return value provides clean per-head maps.

#### Section 3: Transformer Embeddings, Sub-layers, Stacks & Weight-Tied Full Model
- **Files:** `src/transformer/layers.py`, `src/transformer/model.py`, `src/transformer/__init__.py`
- **Effort:** 3.5 | **PDF Mapping:** Part 1 (Mods 1, 2, 3; Embedding, FFN, Add&Norm, Output Layer), **Notes 3, 4, 5**
- **Deliverables:**
  - `TransformerEmbedding(nn.Module)` (Note 3, Part 1 Mods 1 & 2):
    - Token `nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)`
    - **Learned** positional `nn.Embedding(max_sequence_length, hidden_size)`
    - Sums token + positional embeddings (optional sqrt(d) scaling disabled by default or documented clearly—let's be explicit and justify!)
    - **NO dropout** in the embedding layer.
    - Explicit length guard raising a clear error if `seq_len > max_sequence_length`.
  - `FeedForward(nn.Module)` (Note 4): position-wise `Linear(d, d_ff) → GELU/ReLU → Dropout(hidden_dropout_prob) → Linear(d_ff, d)` using `torch.nn` directly.
  - `AddAndNorm(nn.Module)` (Note 4): Post-LN residual block `LayerNorm(x + Dropout(sublayer_out))` matching the PDF diagram (with `hidden_dropout_prob`).
  - Modular building blocks (Note 5):
    - `EncoderLayer`: Self-MHA → Add&Norm → FFN → Add&Norm
    - `DecoderLayer`: Masked Self-MHA → Add&Norm → Cross-MHA → Add&Norm → FFN → Add&Norm
    - `TransformerEncoder`: `nn.ModuleList` of `num_encoder_layers` encoder layers
    - `TransformerDecoder`: `nn.ModuleList` of `num_decoder_layers` decoder layers
  - Single unified class `TransformerSeq2Seq(nn.Module)` (Note 5):
    - Separate encoder and decoder `TransformerEmbedding` instances
    - **Weight tying** (Part 1 Mod 3): `output_projection.weight = decoder_embedding.token_embedding.weight` (verified with `is` identity check in tests; no duplicate parameters!)
    - `forward(src, tgt_in, return_attentions=False)` returning `(logits, attentions_dict)` or `logits`
    - `encode(src)` returning `(memory, src_mask)` for autoregressive decoding
    - `decode_step(tgt_seq, memory, src_mask, return_attentions=False)` returning `(next_token_logits, cross_attentions)` — matches Member 2's contract for Member 3's beam search!
- **Done when:** All unit tests pass (weight tying shares exact tensor storage, learned pos emb receives gradients, zero dropout in embeddings and attention weights, causal invariance holds during forward pass, pad tokens in input do not influence non-pad outputs, end-to-end backward pass converges on a tiny overfit copy/translation test).

---

### Member 2 — Complete RNN Seq2Seq Architecture & Training/Checkpointing Engine

#### Section 4: Bi-LSTM Encoder & Learned Decoder State Bridge
- **Files:** `src/rnn/encoder.py`
- **Effort:** 2.0 | **PDF Mapping:** Part 2 (Encoder Bi-LSTM, Decoder Initialization)
- **Deliverables:**
  - `BiLSTMEncoder(nn.Module)` using built-in `nn.LSTM` (allowed by PDF).
  - Token embedding layer with `padding_idx=pad_id` and dropout (`lstm_dropout`).
  - Uses `pack_padded_sequence(..., enforce_sorted=False)` and `pad_packed_sequence` so padding tokens never corrupt backward LSTM hidden states.
  - Concatenates forward and backward hidden states → `encoder_outputs` of shape `(B, src_len, 2*h)` (or `(B, src_len, h)` when `encoder_bidirectional=False` for ablation experiments).
  - **Learned Linear Projection Bridge** mapping encoder final `(h_n, c_n)` (forward + backward concatenated per layer) through learned `nn.Linear(2*h, h)` + `tanh` into decoder initial `(h_0, c_0)` of shape `(num_layers, B, h)`. Handles both `num_layers=1` and `num_layers=2` cleanly.
- **Done when:** Variable-length padded batches yield identical outputs/final states regardless of trailing padding length; supports both 1 and 2 layers and bidirectional on/off toggle.

#### Section 5: Masked Additive (Bahdanau) Attention Module
- **Files:** `src/rnn/attention.py`
- **Effort:** 2.5 | **PDF Mapping:** Part 2 (Additive Attention), **Note 7**
- **Deliverables:**
  - `AdditiveAttention(nn.Module)` computing Bahdanau alignment scores:
    $$e_{t,i} = v^\top \tanh(W_a s_{t-1} + U_a h_i)$$
  - Accepts decoder top-layer hidden state `(B, h)`, encoder outputs `(B, src_len, enc_dim)`, and source padding mask `(B, src_len)` from Member 1's `create_rnn_padding_mask`.
  - Masks padded source positions with `-inf` (or large negative finite value) before softmax so pad tokens receive `0.0` weight.
  - Returns `(context_vector, attn_weights)` with shapes `(B, enc_dim)` and `(B, src_len)`.
  - Precomputes/allows caching `U_a(encoder_outputs)` once per source sentence for fast decoding during training and beam search.
- **Done when:** Attention weights sum to `1.0` over valid tokens, equal `0.0` on pad tokens, and match a manual step-by-step reference calculation.

#### Section 6: Unidirectional LSTM Decoder, Output Layer & Full RNN Seq2Seq
- **Files:** `src/rnn/model.py`, `src/rnn/__init__.py`
- **Effort:** 2.5 | **PDF Mapping:** Part 2 (Decoder Step, Output Layer), **Note 7**
- **Deliverables:**
  - `LSTMDecoder(nn.Module)`:
    - Target embedding `(B, d)` with `padding_idx=pad_id` and dropout.
    - At each step `t`: runs `AdditiveAttention` using previous top-layer hidden state `h[-1]` → `context (B, enc_dim)` and `attn_weights (B, src_len)`.
    - Concatenates `[embedded_token, context]` → input to unidirectional `nn.LSTM` (input size `d + enc_dim`, hidden size `h`, `num_layers`).
    - **Output Projection Layer** matching the PDF exactly: concatenates **`[decoder_hidden_state, context_vector, previous_token_embedding]`** (`h + enc_dim + d`) → `nn.Linear(h + enc_dim + d, target_vocab_size)`.
  - Full `RNNSeq2Seq(nn.Module)` class:
    - `forward(src, tgt_in, src_lengths=None, teacher_forcing_ratio=1.0, return_attentions=False)`
    - `encode(src, src_lengths=None)` → `(encoder_outputs, (h_0, c_0), src_mask)`
    - `decode_step(prev_token, state, encoder_outputs, src_mask)` → `(logits, new_state, attn_weights)`
    - Implements the unified model contract so Member 2's trainer and Member 3's beam search/visualizer work seamlessly on both models.
- **Done when:** Forward/backward works with `num_layers=1` and `num_layers=2`, teacher forcing works for ratios `0.0`, `0.5`, and `1.0`, and model can overfit a tiny synthetic batch.

#### Section 7: Shared Training Engine & Checkpoint Manager
- **Files:** `src/checkpoint.py`, `src/train.py`
- **Effort:** 3.5 | **PDF Mapping:** Training & loss masking (Part 1 & 2), **Note 8**, **Note 9**
- **Deliverables:**
  - `src/checkpoint.py` (Note 8):
    - `save_checkpoint(path, model, optimizer, epoch, best_val_loss, config, metadata=None)`
    - `load_checkpoint(path, model, optimizer=None, map_location="cpu")` returning metadata dict (`epoch`, `best_val_loss`, `config`, etc.)
    - `build_model_from_checkpoint(path, device)` reconstructing the exact `TransformerSeq2Seq` or `RNNSeq2Seq` architecture from saved config (crucial for live discussion demos!).
    - Automatic `best.pt` and `latest.pt` tracking with JSON metrics history.
  - `src/train.py`:
    - Unified training & validation loop supporting `--model transformer|rnn`.
    - `nn.CrossEntropyLoss(ignore_index=pad_id)` strictly excluding padding tokens from loss calculation.
    - Adam optimizer, configurable learning rate, gradient clipping (`clip_grad_norm_`), optional LR scheduler / early stopping, seed control for reproducibility.
    - Logs epoch train loss, val loss, perplexity, elapsed time, and learning rate to console and `history.json`.
    - Supports `--resume path/to/latest.pt` to continue interrupted training seamlessly.
    - CLI overrides for all key hyperparameters (feeds directly into Member 3's experimentation suite).
- **Done when:** Saving/loading a checkpoint restores exact loss and predictions (bit-for-bit on same device), `--resume` continues epoch numbering cleanly, and both Transformer and RNN train end-to-end with decreasing loss.

---

### Member 3 — Decoding, Evaluation, Visualization, Experiments & Live Demo

#### Section 8: Beam Search & Greedy Decoding Module
- **Files:** `src/decode.py`
- **Effort:** 3.5 | **PDF Mapping:** **Note 6**, **Note 7**
- **Deliverables:**
  - From-scratch **Beam Search** (`beam_search_decode`) supporting **both** `TransformerSeq2Seq` and `RNNSeq2Seq` through the shared `encode()` / `decode_step()` contract.
  - Configurable `beam_size` (e.g., `k=1, 3, 5`), `max_len`, and **length normalization penalty** (e.g., Google NMT formula `((5 + len)/6)^alpha` or `score / len^alpha` — clearly documented and justified for Note 10).
  - Properly handles `BOS` start token, `EOS` early termination of finished hypotheses, and avoids expanding finished beams.
  - Captures per-step attention weights for the winning hypothesis (Transformer cross-attention averaged/per-head, RNN additive attention) so Member 3's visualizer can plot generated translations.
  - **Greedy decoding** (`greedy_decode`) implemented alongside beam search for direct quality/speed comparison.
- **Done when:** `beam_size=1` produces identical output to `greedy_decode`, `beam_size > 1` achieves equal or higher log-probability than greedy on all test sentences, and both models return valid decoded IDs + attention tensors.

#### Section 9: BLEU Evaluation & Live Interactive Translation CLI
- **Files:** `src/evaluate.py`, `translate_live.py`
- **Effort:** 3.5 | **PDF Mapping:** **Note 6**, **Note 9**
- **Deliverables:**
  - `src/evaluate.py`:
    - **From-scratch BLEU score** implementation (1- to 4-gram clipped precision, geometric mean with smoothing option for short sentences, and exact brevity penalty `BP`).
    - Corpus-level BLEU and sentence-level BLEU on the `test` split for both models (comparing greedy vs. beam search across beam sizes `1, 3, 5`).
    - Saves quantitative summary JSON + qualitative sample table (source, reference, Transformer output, RNN output).
  - `translate_live.py` (**Note 9** — Live Discussion Tool):
    - Loads a saved checkpoint (`best.pt`) for either or both models side-by-side.
    - Interactive REPL: type any French sentence → prints English translation (greedy & beam search), inference latency, token breakdown, and optional `--save-attn` heatmap image path.
    - Also supports one-shot `--text "..."` mode and `--compare` mode running Transformer and RNN simultaneously on the same sentence.
- **Done when:** BLEU matches standard expected values on known test cases (exact match = `100.0`, completely disjoint = `0.0`, short candidate properly penalized by BP), and `translate_live.py` loads checkpoints in seconds and translates typed French sentences live.

#### Section 10: Attention Weight Visualization & Hyperparameter Experimentation Suite
- **Files:** `src/visualize.py`, `src/experiments.py`
- **Effort:** 3.5 | **PDF Mapping:** **Note 7**, Hyperparameter experimentation requirement (Parts 1 & 2)
- **Deliverables:**
  - `src/visualize.py` (Note 7):
    - **Transformer attention heatmaps:**
      - Encoder self-attention (per-head grid and head-averaged)
      - Decoder causal self-attention (visually confirming upper triangle is zero!)
      - Encoder–decoder cross-attention (alignment between French source subwords and English target subwords)
    - **RNN Additive Attention heatmap:** French source subwords vs. generated English subwords.
    - **Training curve plots:** train/val loss and perplexity comparing baseline and tuned runs for both architectures.
    - Saves crisp high-DPI PNGs labeled with decoded BPE subword tokens into `outputs/figures/`.
  - `src/experiments.py`:
    - Reproducible runner executing controlled ablations/sweeps around the PDF baseline configs:
      - **Transformer experiments:** e.g. `hidden_size` (32 vs 64/128), `num_attention_heads` (4 vs 8), `num_layers` (2 vs 3 vs 4), `hidden_dropout_prob` (0.0 vs 0.1 vs 0.2), `learning_rate` (5e-4 vs 1e-3 vs 2e-3), `max_sequence_length`.
      - **RNN experiments:** e.g. `embed_size` (128 vs 256), `hidden_size` (256 vs 512), `num_layers` (1 vs 2), `lstm_dropout` (0.1 vs 0.3 vs 0.5), `encoder_bidirectional` (True vs False), `learning_rate`.
    - Logs parameter count, best val loss, test BLEU, and training time into `outputs/experiments_summary.csv` and a concise justification markdown table.
- **Done when:** Generates clean labeled heatmaps for both models, produces reproducible experiment comparison tables, and clearly justifies final hyperparameter choices for the discussion.

---

## 3. Shared Interface Contracts (Zero-Friction Integration)

All three members rely on these exact conventions (defined in Member 1's `src/config.py` and `src/data.py`):

1. **Boolean Mask Convention:**
   - `True` = **valid (keep / attend)**
   - `False` = **masked (padding / future token — ignore)**
   - Transformer masks:
     - `src_mask`: `(B, 1, 1, S)` (bool)
     - `tgt_mask`: `(B, 1, T, T)` (bool, causal AND target-padding)
   - RNN mask:
     - `rnn_src_mask`: `(B, S)` (bool)

2. **Sequence Shifting Convention (Teacher Forcing):**
   - Full tokenized target sentence: `[BOS, y_1, y_2, ..., y_m, EOS, PAD, ...]`
   - Decoder input `tgt_in = tgt[:, :-1]`
   - Loss target `tgt_out = tgt[:, 1:]`
   - Loss ignores `pad_id`: `nn.CrossEntropyLoss(ignore_index=pad_id)`

3. **Model Forward & Decoding Signatures:**
   - **Transformer (`TransformerSeq2Seq`):**
     - `logits, attn = model(src, tgt_in, return_attentions=True)`
       - `logits`: `(B, T, V_tgt)`
       - `attn`: dict with `"encoder_self"`, `"decoder_self"`, `"cross"` (each a list of per-layer tensors of shape `(B, H, L_q, L_k)`)
     - `memory, src_mask = model.encode(src)`
     - `logits, cross_attn = model.decode_step(tgt_seq, memory, src_mask, return_attentions=True)`
       - `logits`: `(B, V_tgt)` (logits for **last** timestep only)
       - `cross_attn`: list of `(B, H, L_tgt, L_src)` per decoder layer
   - **RNN (`RNNSeq2Seq`):**
     - `logits, attn = model(src, tgt_in, src_lengths=src_lengths, teacher_forcing_ratio=1.0, return_attentions=True)`
       - `logits`: `(B, T, V_tgt)`
       - `attn`: tensor `(B, T, S)`
     - `enc_out, state, src_mask = model.encode(src, src_lengths=src_lengths)`
     - `logits, new_state, step_attn = model.decode_step(prev_token, state, enc_out, src_mask)`
       - `prev_token`: `(B,)`
       - `logits`: `(B, V_tgt)`
       - `step_attn`: `(B, S)`

4. **Repository Layout:**
   ```
   Lab3/
   ├── Lab 3 - Sequence-to-Sequence Models.pdf
   ├── LAB3_SECTIONING.md          # This plan
   ├── MEMBER1_EXPLANATION.md      # Deep code walkthrough for Member 1
   ├── LIVE_RUN_MANUAL.md          # Step-by-step live run instructions
   ├── requirements.txt
   ├── data/                       # Downloaded dataset & BPE tokenizers (from course Drive)
   ├── src/
   │   ├── __init__.py
   │   ├── config.py               # [M1 - S1]
   │   ├── data.py                 # [M1 - S1]
   │   ├── transformer/
   │   │   ├── __init__.py         # [M1 - S3]
   │   │   ├── attention.py        # [M1 - S2]
   │   │   ├── layers.py           # [M1 - S3]
   │   │   └── model.py            # [M1 - S3]
   │   ├── rnn/
   │   │   ├── __init__.py         # [M2 - S6]
   │   │   ├── encoder.py          # [M2 - S4]
   │   │   ├── attention.py        # [M2 - S5]
   │   │   └── model.py            # [M2 - S6]
   │   ├── checkpoint.py           # [M2 - S7]
   │   ├── train.py                # [M2 - S7]
   │   ├── decode.py               # [M3 - S8]
   │   ├── evaluate.py             # [M3 - S9]
   │   ├── visualize.py            # [M3 - S10]
   │   └── experiments.py          # [M3 - S10]
   ├── translate_live.py           # [M3 - S9]
   ├── run_member1_demo.py         # [M1 - standalone live verification]
   └── tests/
       └── test_member1.py         # [M1 - unit & constraint tests]
   ```

---

## 4. Compliance Checklist Against Lab 3 Notes & Guidelines

| Lab Requirement / Note | Assigned Section(s) | How We Guarantee Compliance |
|---|---|---|
| Part 1 Mod 1: **Learned** positional embeddings (not sinusoidal) | S3 (`src/transformer/layers.py`) | `nn.Embedding(max_sequence_length, hidden_size)` trained by backprop |
| Part 1 Mod 2: **No dropout** in embedding layer and attention weights | S2 & S3 | Zero dropout module in `TransformerEmbedding` and `MultiHeadAttention`; verified by unit tests |
| Part 1 Mod 3: **Weight tying** between decoder input embeddings & output projection | S3 (`src/transformer/model.py`) | `self.output_projection.weight = self.decoder_embedding.token_embedding.weight`; verified by `is` identity check |
| Part 1: Separate encoder & decoder embedding layers | S3 (`src/transformer/model.py`) | Two distinct `TransformerEmbedding` modules |
| Part 1 & 2: Padding tokens ignored by attention and excluded from loss | S1, S2, S5, S7 | Masked out before softmax (`0.0` weight) + `CrossEntropyLoss(ignore_index=pad_id)` |
| Part 2: Built-in LSTM allowed; Bi-LSTM encoder + uni-LSTM decoder + linear state bridge + additive attention + `[h, ctx, emb]` output layer | S4, S5, S6 | Explicitly matches every bullet of Part 2 |
| **Note 1:** `transformers` package used **only** for tokenization | S1 (`src/data.py`) | Only tokenizer classes imported; static scan in `tests/test_member1.py` enforces this |
| **Note 2:** Vectorized MHA; NO `nn.MultiheadAttention` or `F.scaled_dot_product_attention` | S2 (`src/transformer/attention.py`) | Pure matmul/transpose/softmax implementation; static scan in `tests/test_member1.py` enforces this |
| **Note 3:** Custom embedding summing token + positional embeddings | S3 (`src/transformer/layers.py`) | `TransformerEmbedding` sums both embeddings directly |
| **Note 4:** FFN & LayerNorm may use `torch.nn` directly | S3 (`src/transformer/layers.py`) | Uses `nn.Linear`, `nn.GELU`, `nn.Dropout`, `nn.LayerNorm` |
| **Note 5:** Modular Transformer combined into a single class | S3 (`src/transformer/model.py`) | Clean sub-modules composed into `TransformerSeq2Seq` |
| **Note 6:** Beam search decoding + BLEU evaluation for both models | S8 & S9 | From-scratch implementations supporting both models |
| **Note 7:** Visualize attention weights of both models | S2, S5, S10 | Models return raw attention tensors; `src/visualize.py` plots labeled heatmaps |
| **Note 8:** Save and load checkpoints | S7 (`src/checkpoint.py`) | Full config + weights + optimizer + epoch + metrics persistence |
| **Note 9:** Be prepared to test live during discussion | S9 + `run_member1_demo.py` | Interactive CLI + exact commands in `LIVE_RUN_MANUAL.md` |
| **Note 10:** Understand every line; logical choices/assumptions | All + `MEMBER1_EXPLANATION.md` | Every design choice is documented and justified; team members must review and own their code |

> [!WARNING]
> **Academic Integrity Reminder (from PDF p. 4):**
> The lab explicitly warns that severe penalties apply to submissions relying heavily on AI-generated code or solutions. Every team member should thoroughly read, understand, test, be able to modify live, and explain every single line and design decision of their assigned sections during the discussion.

---

## 5. Recommended Integration Order

1. **First (Now — Complete):** Member 1 implements **S1, S2, S3** + unit tests + live demo script. Everyone pulls this foundation.
2. **In Parallel:**
   - Member 2 downloads the course dataset & BPE tokenizers into `data/`, implements **S4, S5, S6** (RNN) and **S7** (`checkpoint.py` + `train.py`), and starts training both baseline models.
   - Member 3 implements **S8** (`decode.py`), **S9** (`evaluate.py` + `translate_live.py`), and **S10** (`visualize.py` + `experiments.py`) against the shared interface contract (can test immediately on Member 1's Transformer while Member 2 finishes the RNN!).
3. **Final Integration & Discussion Prep:** Train baseline + tuned checkpoints for both models, run `evaluate.py` and `visualize.py`, test `translate_live.py` live, and verify every team member can walk through their code line by line.
