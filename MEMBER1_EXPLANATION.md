# Member 1 Code Explanation (Sections 1, 2, 3)

This guide explains **every file, formula, tensor shape, and design decision** in Member 1's implementation so you can confidently understand, modify, and defend every single line during the Lab 3 discussion (**Note 10**).

---

## Files Owned by Member 1

| Section | File(s) | Purpose |
|---|---|---|
| **S1** | [src/config.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/config.py) | Baseline hyperparameters (Transformer & RNN), validation, serialization |
| **S1** | [src/data.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/data.py) | BPE tokenizer loader (Note 1), dataset loader, dynamic padding, masks |
| **S2** | [src/transformer/attention.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/transformer/attention.py) | Vectorized Multi-Head Attention from scratch (Note 2) |
| **S3** | [src/transformer/layers.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/transformer/layers.py) | Custom embedding (learned pos, no dropout), FFN, Add&Norm (Notes 3 & 4) |
| **S3** | [src/transformer/model.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/transformer/model.py) | Modular encoder/decoder stacks & weight-tied `TransformerSeq2Seq` (Note 5) |
| **Verify** | [tests/test_member1.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/tests/test_member1.py) | Unit tests + AST compliance checks + overfit sanity test |
| **Demo** | [run_member1_demo.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/run_member1_demo.py) | Standalone live verification & greedy translation demo |

---

## 1. Configuration (`src/config.py`)

We use Python `@dataclass` objects so every hyperparameter has:
- **Exact PDF baseline defaults:**
  - `TransformerConfig`: `hidden_size=32`, `intermediate_size=128` (`32 × 4`), `num_attention_heads=4`, `num_encoder_layers=3`, `num_decoder_layers=3`, `max_sequence_length=32`, `hidden_dropout_prob=0.1`, `batch_size=32`, `learning_rate=1e-3`, `max_epochs=10`, `tie_weights=True`.
  - `RNNConfig`: `embed_size=256`, `hidden_size=512`, `encoder_bidirectional=True`, `num_layers=1`, `lstm_dropout=0.3`, `batch_size=32`, `learning_rate=1e-3`, `max_epochs=10`.
- **Automatic validation (`validate()`):** fails immediately with a clear message if, for example, `hidden_size` is not divisible by `num_attention_heads` or `hidden_dropout_prob >= 1.0`.
- **Checkpoint serialization (`to_dict()` / `from_dict()`):** Member 2 saves these dicts inside `.pt` checkpoints (Note 8) so Member 3's live script can rebuild the exact model architecture automatically.
- **Why `tgt_pad_id` is separate from `pad_id`:** French and English use *separate* BPE tokenizers, so having a separate `tgt_pad_id` avoids silent bugs if their padding IDs ever differ.

---

## 2. Data Pipeline, BPE Tokenization & Masks (`src/data.py`)

### Strict Note 1 Compliance
`transformers` is imported **lazily inside `load_bpe_tokenizer()`** and only imports two tokenizer classes: `AutoTokenizer` and `PreTrainedTokenizerFast`. No Transformer models, layers, schedulers, or trainers from `transformers` are ever used.

### `TokenizerAdapter` & `SimpleDemoTokenizer`
- `TokenizerAdapter` gives the rest of the team one clean interface (`encode`, `decode`, `convert_ids_to_tokens`, `vocab_size`, `pad_id`, `bos_id`, `eos_id`, `unk_id`).
- `load_bpe_tokenizer(path)` accepts **either** a tokenizer directory (`AutoTokenizer.from_pretrained`) **or** a single `.json` tokenizer file (`PreTrainedTokenizerFast(tokenizer_file=path)`).
- `_resolve_special_id(...)` checks standard HuggingFace attributes first (`pad_token_id`, `bos_token_id`, `eos_token_id`, `cls_token_id`, `sep_token_id`) and falls back to common vocab strings (`<pad>`, `[PAD]`, `<s>`, `[CLS]`, `</s>`, `[SEP]`, etc.).
- `SimpleDemoTokenizer` is **only** for offline unit tests and smoke runs before the course Drive dataset is downloaded—never for final reported training.

### Sequence Bounds (`encode_with_bounds`)
Because learned positional embeddings have a fixed lookup table of size `max_sequence_length` (e.g., 32), every tokenized sequence is built as:
```text
[BOS] + content_tokens[:max_sequence_length - 2] + [EOS]
```
This guarantees:
1. Every sequence starts with `BOS` and ends with `EOS`.
2. Total length is **always** `<= max_sequence_length` (no index-out-of-bounds crash).

### Dynamic Padding & Teacher-Forcing Shift (`make_collate_fn`)
Instead of padding every batch to `max_sequence_length = 32`, we pad each batch only to the **longest sentence in that batch**. That produces identical math (thanks to masking) while making training noticeably faster on CPU/GPU.

Each `Batch` object contains:
- `src`: `(B, S)` — padded French sequences
- `tgt`: `(B, T_full)` — padded English sequences `[BOS, w_1, w_2, ..., w_m, EOS, PAD, ...]`
- `tgt_in = tgt[:, :-1]`: `(B, T_full - 1)` — fed into the decoder (`[BOS, w_1, ..., w_m]`)
- `tgt_out = tgt[:, 1:]`: `(B, T_full - 1)` — expected next tokens for loss (`[w_1, ..., w_m, EOS]`)
- `src_lengths`, `tgt_lengths`: `(B,)` — true unpadded lengths (used by Member 2's `pack_padded_sequence`)

**Why shift by 1?** At position `t`, the decoder sees tokens `0..t` (`tgt_in[:, :t+1]`) and must predict token `t+1` (`tgt_out[:, t]`).

### Unified Boolean Mask Convention
Every mask in the entire repo uses:
- **`True` = valid token (keep / attend)**
- **`False` = masked token (padding or future token / ignore)**

| Function | Output Shape | Used By | Purpose |
|---|---|---|---|
| `create_padding_mask(seq, pad_id)` | `(B, 1, 1, L)` | Transformer encoder self-attn & decoder cross-attn | Blocks attending to `<pad>` tokens in `seq` |
| `create_causal_mask(L)` | `(1, 1, L, L)` | Transformer decoder self-attn | Lower-triangular: position `i` sees only `j <= i` |
| `create_decoder_mask(tgt, pad_id)` | `(B, 1, T, T)` | Transformer decoder self-attn | Combines `padding_mask & causal_mask` |
| `create_rnn_padding_mask(seq, pad_id)` | `(B, L)` | Member 2's Additive Attention | Blocks `<pad>` source positions |

---

## 3. Vectorized Multi-Head Attention (`src/transformer/attention.py`)

### Math
For each head $h \in \{1, \dots, H\}$ with head dimension $d_k = D / H$:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

Instead of looping over $H$ heads, we compute **all heads in one batched matrix multiplication**:

| Step | Operation | Tensor Shape |
|---|---|---|
| Input | `query`, `key`, `value` | `(B, L_q, D)`, `(B, L_k, D)`, `(B, L_k, D)` |
| Project | `w_q(Q)`, `w_k(K)`, `w_v(V)` | `(B, L, D)` |
| `_split_heads` | `.view(B, L, H, d_k).transpose(1, 2)` | `(B, H, L, d_k)` |
| Scores | `matmul(Q, K.transpose(-2, -1)) / sqrt(d_k)` | `(B, H, L_q, L_k)` |
| Mask + Softmax | `masked_fill(~mask, neg_fill)` → `softmax(dim=-1)` → `* mask` | `(B, H, L_q, L_k)` |
| Context | `matmul(attn_weights, V)` | `(B, H, L_q, d_k)` |
| `_merge_heads` | `.transpose(1, 2).contiguous().view(B, L_q, D)` | `(B, L_q, D)` |
| Output | `w_o(context)` | `(B, L_q, D)` |

### Key Design Choices (Great Discussion Points!)
1. **Why divide by $\sqrt{d_k}$?** Dot products grow in variance proportionally to $d_k$. Without scaling, large scores push `softmax` into flat saturated regions with vanishingly small gradients.
2. **Why `.contiguous()` before `.view(...)`?** `transpose(1, 2)` swaps strides without moving memory; `.contiguous()` packs the memory sequentially so `.view(B, L_q, D)` is valid.
3. **Why finite `neg_fill = -1e9` (fp32) instead of `-inf`?**
   - On normal rows (at least one valid key), `exp(-1e9 - max_valid) == 0.0` in float32, so behavior is identical to `-inf`.
   - On a **fully-masked row** (e.g., an all-pad row), `softmax([-inf, -inf, ...])` returns `NaN`, and `NaN * 0.0` stays `NaN`—corrupting gradients! Finite `-1e9` produces finite values, and multiplying by `bool_mask.to(dtype)` forces exact `0.0` attention weights with zero `NaN` gradients.
4. **Why NO dropout on `attn_weights`?** Explicitly required by Lab 3 PDF Part 1 Modification 2.
5. **Why return `(output, attn_weights)`?** So Member 3 can visualize encoder self-attention, decoder causal self-attention, and cross-attention heatmaps (Note 7).
6. **Note 2 Compliance:** Pure tensor operations only—neither `nn.MultiheadAttention` nor `F.scaled_dot_product_attention` is used anywhere (verified automatically via AST scan in `tests/test_member1.py`).

---

## 4. Embedding, FFN & Add&Norm (`src/transformer/layers.py`)

### `TransformerEmbedding`
- `token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)`
  - `padding_idx=pad_id` keeps the `<pad>` vector at all zeros so padding doesn't accumulate meaningless embedding noise.
- `position_embedding = nn.Embedding(max_sequence_length, hidden_size)`
  - **Learned** positional embeddings (Part 1 Modification 1 — **not** sinusoidal!). Each position index `0, 1, ..., L-1` has its own trainable vector updated by backpropagation.
- **Sum:** `output = tok_emb + pos_emb` (`(B, L, D) + (1, L, D)` via broadcasting).
- **No dropout** (Part 1 Modification 2).
- **`scale_embeddings=False` by default:** The PDF (Note 3) explicitly says to compute and sum token and positional embeddings. Keeping scaling off matches the prompt literally; it stays toggleable via config if Member 3 wants to ablate $\sqrt{d}$ scaling during experimentation.
- **Length guard:** Raises a clear `ValueError` if `seq_len > max_sequence_length`.

### `FeedForward` (Note 4)
Uses `torch.nn` directly:
```text
Linear(hidden_size -> intermediate_size) -> GELU -> Dropout(0.1) -> Linear(intermediate_size -> hidden_size)
```
Applied identically and independently to each token position (`32 -> 128 -> 32` in the baseline). We default to `GELU` (smooth, standard in modern Transformers) with `relu` available via config.

### `AddAndNorm` (Note 4)
Post-LN block matching the exact architecture diagram on Page 1 of the PDF:
```python
LayerNorm(x + Dropout(sublayer_output))
```
Notice `hidden_dropout_prob` is applied to **sub-layer outputs** before the residual addition — *not* to embeddings or attention weights (honoring Part 1 Modification 2).

---

## 5. Modular Blocks & Full `TransformerSeq2Seq` (`src/transformer/model.py`)

Following **Note 5**, each conceptual block is its own clean module assembled into one top-level class:

```text
TransformerSeq2Seq
├── encoder_embedding  (TransformerEmbedding — French vocab, separate weights)
├── decoder_embedding  (TransformerEmbedding — English vocab, separate weights)
├── encoder            (TransformerEncoder — 3 × EncoderLayer)
│     └── EncoderLayer: Self-MHA -> Add&Norm -> FFN -> Add&Norm
├── decoder            (TransformerDecoder — 3 × DecoderLayer)
│     └── DecoderLayer: Masked Self-MHA -> Add&Norm -> Cross-MHA -> Add&Norm -> FFN -> Add&Norm
└── output_projection  (Linear hidden_size -> tgt_vocab_size, bias=False)
      └── weight TIED to decoder_embedding.token_embedding.weight
```

### Weight Tying (Part 1 Modification 3)
```python
if config.tie_weights:
    self.output_projection.weight = self.decoder_embedding.token_embedding.weight
```
- `output_projection.weight` has shape `(V_tgt, D)` and `token_embedding.weight` also has shape `(V_tgt, D)` — exact same matrix!
- **Why `bias=False`?** Tying reuses the embedding matrix directly with no extra vocabulary bias vector.
- **Why tie *after* `_init_parameters()`?** If we tied before `_init_parameters()`, `nn.Linear`'s Xavier init would overwrite the embedding's `N(0, 0.02)` init (and un-zero the `padding_idx` row!). Tying after keeps the embedding initialized cleanly with `N(0, 0.02)` and `padding_idx` strictly zero.
- **Benefit:** Saves `V_tgt × D` parameters (e.g., `8,000 × 32 = 256,000` parameters at baseline!) and encourages tokens with similar embeddings to share similar output scores.

### API Contract Used by Members 2 & 3
- `logits = model(src, tgt_in)` — training pass (`(B, T, V_tgt)`)
- `logits, attn_dict = model(src, tgt_in, return_attentions=True)` — returns `"encoder_self"`, `"decoder_self"`, `"cross"` lists (one `(B, H, L_q, L_k)` tensor per layer)
- `memory, src_mask = model.encode(src)` — runs the encoder **once** per sentence during beam search
- `last_logits, cross_attns = model.decode_step(tgt_seq, memory, src_mask)` — returns next-token logits `(B, V_tgt)` for the latest step

---

## 6. Verification Tests (`tests/test_member1.py`)

Our test suite proves every single guarantee mathematically and structurally:
1. **Static AST compliance:** No `MultiheadAttention`/`scaled_dot_product_attention` in `src/transformer/`; no non-tokenizer `transformers` imports in `src/`.
2. **MHA correctness:** Matches an explicit slow Python loop reference (`_reference_mha_loop`) to `1e-5`.
3. **Zero dropout checks:** Asserts zero `nn.Dropout` submodules inside both `MultiHeadAttention` and `TransformerEmbedding`.
4. **NaN safety:** Fully-masked query rows emit exact `0.0` weights and strictly finite gradients.
5. **Weight tying identity:** Uses Python `is` to confirm shared tensor storage and verifies exact parameter savings of `V_tgt × D`.
6. **Causal invariance:** Changing future tokens in `tgt_in` produces `0` change in earlier logits.
7. **Padding invariance:** Appending trailing `<pad>` tokens to `src` produces `0` change in encoder states for real tokens.
8. **Learning sanity check:** Overfits a synthetic batch (loss drops by >75% in 80 steps) with `CrossEntropyLoss(ignore_index=pad_id)`.

---

## 7. Quick Likely Discussion Questions & Answers

- **Q: Why can't the decoder use a padding mask alone in self-attention?**
  A: During training we feed the whole target sentence in parallel (teacher forcing). Without the causal mask, position `t` could simply copy token `t+1` from the input instead of predicting it.
- **Q: What happens if you increase `hidden_size` from 32 to 64 while keeping `num_attention_heads=4`?**
  A: `head_dim` increases from `8` to `16`, and `scale` updates automatically to `sqrt(16) = 4`. Parameter count grows roughly 4× in the linear layers.
- **Q: Why are there two separate `TransformerEmbedding` layers instead of one?**
  A: Source (French) and target (English) have separate BPE vocabularies, token ID spaces, and positional patterns. Weight tying only applies between the *decoder's* input embedding and the *output* projection (both in English vocab space).
- **Q: Where are padding tokens excluded during training?**
  A: In two places: (1) Attention masks zero out pad keys before aggregating `V`; (2) `CrossEntropyLoss(ignore_index=tgt_pad_id)` excludes pad positions from the loss and gradient.
