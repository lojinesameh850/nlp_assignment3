# Member 2 Code Explanation (Sections 4, 5, 6, 7)

A line-by-line walkthrough of the RNN seq2seq model (PDF Part 2) and the shared
training / checkpoint engine (Note 8), in the order the data flows through it.

| Section | File | What it does |
|---|---|---|
| S4 | [src/rnn/encoder.py](src/rnn/encoder.py) | Bi-LSTM encoder + learned bridge to the decoder's initial (h0, c0) |
| S5 | [src/rnn/attention.py](src/rnn/attention.py) | Masked additive (Bahdanau) attention |
| S6 | [src/rnn/model.py](src/rnn/model.py) | LSTM decoder step, output layer, and the full `RNNSeq2Seq` |
| S6 | [src/rnn/\_\_init\_\_.py](src/rnn/__init__.py) | Package exports |
| S7 | [src/checkpoint.py](src/checkpoint.py) | Save / load / rebuild checkpoints, `best.pt` + `latest.pt` + `history.json` |
| S7 | [src/train.py](src/train.py) | One training loop for both models (CLI) |
| Check | [tests/test_member2.py](tests/test_member2.py) | 10 unit tests |
| Demo | [run_member2_demo.py](run_member2_demo.py) | Load a checkpoint, translate, show the attention alignment |

Notation (same as the PDF and lectures): `B` batch size, `S` source length, `T` target
length, `d` = `embed_size` (256), `h` = `hidden_size` (512), `V` vocabulary size.

---

## The big picture: one sentence through the model

```
French ids (B,S) ──Embedding──► (B,S,d) ──Bi-LSTM──► encoder_outputs (B,S,2h)
                                             │
                               final states (h_n, c_n) of both directions
                                             │ concat [fwd;bwd] → Linear (the bridge)
                                             ▼
                                  decoder initial state (h0, c0)  (layers,B,h)

for every target step t:
    prev token y_{t-1} ──Embedding──► emb (B,d)
    query = previous decoder hidden s_{t-1}
    context, α = AdditiveAttention(query, encoder_outputs, mask)     (B,2h), (B,S)
    s_t = LSTM([emb ; context], previous state)                        (B,h)
    logits = Linear([s_t ; context ; emb])                             (B,V)
```

Each PDF bullet maps to one piece:

| PDF Part 2 bullet | Code |
|---|---|
| Encoder (Bi-LSTM), states concatenated | `BiLSTMEncoder.lstm` with `bidirectional=True` → outputs are `[fwd; bwd]` |
| Decoder initialization by learned linear projections | `BiLSTMEncoder.bridge_h`, `bridge_c` |
| Additive attention | `AdditiveAttention` |
| Decoder step uses previous token embedding + context | `LSTMDecoder.forward_step`, `lstm_input = [embedded ; context]` |
| Output layer combines hidden, context, previous embedding | `LSTMDecoder.output_projection` over `[output ; context ; embedded]` |
| "You can use built-in LSTM" | `nn.LSTM` |

---

## S4 — `src/rnn/encoder.py`

### Constructor
```python
self.num_directions = 2 if bidirectional else 1
self.output_size = hidden_size * self.num_directions
```
Every encoder output vector is the forward state concatenated with the backward state
(Lecture 07: `h_t = [→h_t ; ←h_t]`), so its size is `2h = 1024`. With
`--no-bidirectional` (an ablation experiment) it is just `h`. The decoder and the
attention read `output_size` instead of assuming `2h`, so both settings work.

```python
self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_id)
```
Turns token ids into `d`-dim vectors. `padding_idx` keeps the PAD row at zero and
never updates it, so PAD carries no information.

```python
self.dropout = nn.Dropout(dropout)
```
`lstm_dropout = 0.3` from the PDF table. It is applied to the embeddings because with
`num_layers = 1` the LSTM's own dropout argument does nothing.

```python
self.lstm = nn.LSTM(input_size=embed_size, hidden_size=hidden_size, num_layers=num_layers,
                    bidirectional=bidirectional, batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0)
```
- `bidirectional=True` makes PyTorch run two LSTMs: one left→right, one right→left. That
  is exactly the PDF's "two LSTM networks that process the input sequence in opposite
  directions".
- `batch_first=True`: tensors are `(B, S, ...)`, matching the rest of the project.
- `nn.LSTM`'s `dropout` only acts **between** stacked layers. With 1 layer we pass 0.0,
  which also avoids PyTorch's warning.

```python
self.bridge_h = nn.Linear(self.output_size, hidden_size)
self.bridge_c = nn.Linear(self.output_size, hidden_size)
```
These are the PDF's "learned linear projections". The encoder's final state has size
`2h` (both directions) but the decoder is unidirectional with size `h`, so we learn a
`2h → h` map, one for the hidden state and one for the cell state.

### `_merge_directions`
```python
state = state.view(self.num_layers, self.num_directions, batch_size, self.hidden_size)
return torch.cat([state[:, d] for d in range(self.num_directions)], dim=-1)
```
`nn.LSTM` returns `h_n` with shape `(num_layers * num_dirs, B, h)`, ordered
`[layer0_fwd, layer0_bwd, layer1_fwd, layer1_bwd, …]`. Reshaping to
`(layers, dirs, B, h)` groups the two directions of each layer, and concatenating
gives `(layers, B, 2h)`. Each **layer** of the decoder is then initialized from the
**same layer** of the encoder, which is why `num_layers=2` works.

### `forward`
```python
if src_lengths is None:
    src_lengths = (src != self.pad_id).sum(dim=1)
lengths_cpu = src_lengths.detach().to("cpu").clamp(min=1)
```
The true sentence lengths. If the caller doesn't pass them (the live demo, beam search),
we count the non-PAD tokens. `pack_padded_sequence` requires lengths on the CPU, and a
length of 0 would crash it, so we clamp to at least 1. Real sentences always have
BOS + EOS, so this never changes real data.

```python
embedded = self.dropout(self.embedding(src))          # (B, S, d)
packed = pack_padded_sequence(embedded, lengths_cpu, batch_first=True, enforce_sorted=False)
packed_out, (h_n, c_n) = self.lstm(packed)
```
**Why packing matters:** sentences in a batch are right-padded to the same length. If we
fed padded tensors straight in, the backward LSTM would start reading at the PAD tokens
at the end, so its final state would come from PAD. The forward final state would
also be taken after the PADs. Packing tells the LSTM each sentence's real length, so
- the forward direction stops at the real last token,
- the backward direction starts from the real last token,
- `h_n, c_n` are the states at the real ends.

`enforce_sorted=False` lets PyTorch sort the batch by length internally, so we don't have to.

```python
encoder_outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src.size(1))
```
Unpack back to a normal `(B, S, 2h)` tensor, with zeros at PAD positions.
`total_length=src.size(1)` keeps `S` equal to the source mask's length even if the
longest sentence in the batch has trailing PAD.

```python
h_cat = self._merge_directions(h_n)            # (layers, B, 2h)
c_cat = self._merge_directions(c_n)
h0 = torch.tanh(self.bridge_h(h_cat))          # (layers, B, h)
c0 = self.bridge_c(c_cat)
```
The decoder initialization. **Design choice (Note 10):** `tanh` is applied to `h0`
only. An LSTM hidden state is `o ⊙ tanh(c)`, so real hidden states always lie in
(-1, 1), and `tanh` keeps `h0` in that range. The cell state `c` is unbounded in a real
LSTM, so we leave `c0` as a plain linear projection. (The sectioning file suggested
`tanh` on both. We changed that for the reason above.)

`.contiguous()` is needed because `nn.LSTM` requires contiguous state tensors.

---

## S5 — `src/rnn/attention.py`

Lecture 09, "Computing attention" + "Types of attention (3. Additive)":

```
e_t,i = g(h_enc_i, h_dec) = vᵀ tanh(W1 h_enc_i + W2 h_dec)
α_t   = softmax(e_t)
a_t   = Σ_i α_t,i h_enc_i        (context vector)
```

```python
MASK_VALUE = -1e9
```
A large but **finite** negative number. `exp(-1e9)` underflows to exactly `0.0`, so PAD
gets zero weight. Unlike `-inf`, a row where everything is masked would give a uniform
distribution instead of `NaN`.

```python
self.W1 = nn.Linear(key_size, attn_size, bias=True)      # W1 h_enc_i
self.W2 = nn.Linear(query_size, attn_size, bias=False)   # W2 h_dec
self.v  = nn.Linear(attn_size, 1, bias=False)            # vᵀ
```
The three learned parameters from the lecture formula, named the same way. `W1` has the
only bias, which plays the role of the `b` inside `tanh`. A second bias in `W2` would be
redundant because the two would just add together. `v` has no bias because adding the
same constant to every score doesn't change a softmax.
`attn_size` is set to `h` by the decoder.

```python
def project_keys(self, encoder_outputs):
    return self.W1(encoder_outputs)
```
`W1 h_enc_i` doesn't depend on the decoder step. We compute it **once per sentence**
(in `RNNSeq2Seq.forward`) and reuse it at all `T` steps, which saves `T-1` big matrix
multiplies. `forward` computes it itself if no cache is passed, so the result is the
same either way (tested in `test_cached_keys_give_same_result`).

```python
energy = torch.tanh(projected_keys + self.W2(query).unsqueeze(1))   # (B,S,attn)
scores = self.v(energy).squeeze(-1)                                 # (B,S)
```
`W2(query)` is `(B, attn)`. `unsqueeze(1)` makes it `(B, 1, attn)` so it **broadcasts**
over all `S` source positions. This computes every `e_t,i` at once, with no Python loop over `i`.

```python
if src_mask is not None:
    scores = scores.masked_fill(~src_mask, MASK_VALUE)
```
`src_mask` comes from Member 1's `create_rnn_padding_mask` (`True` = real token). `~`
flips it so we fill the **PAD** positions.

```python
weights = torch.softmax(scores, dim=-1)
context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
```
Softmax over the source positions gives `α`. The context is the weighted sum, written
as a batched matrix product: `(B,1,S) @ (B,S,2h) = (B,1,2h)` → `(B,2h)`.
Returns `(context, weights)`. The weights are what Member 3 draws as the RNN attention
heatmap (Note 7).

---

## S6 — `src/rnn/model.py`

### `LSTMDecoder.__init__`
```python
self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_id)
```
A **separate** target-language embedding. Lecture 08: "the encoder and decoder have
separate word embeddings".

```python
self.attention = AdditiveAttention(query_size=hidden_size, key_size=enc_output_size, attn_size=hidden_size)
```
The query is the decoder hidden state (`h`). The keys are encoder outputs (`2h`).

```python
self.lstm = nn.LSTM(input_size=embed_size + enc_output_size, hidden_size=hidden_size, ...)
```
**Unidirectional** (the default). Lecture 08: "Decoder RNN has to be unidirectional".
It generates left to right and cannot see future words. Its input each step is
`[previous token embedding ; context]`, which is the PDF's "Decoder Step" bullet, so its size is `d + 2h`.

```python
self.output_projection = nn.Linear(hidden_size + enc_output_size + embed_size, vocab_size)
```
The PDF's output layer combines the decoder hidden state, the context vector, and the
previous token embedding. Its input size is `h + 2h + d = 512 + 1024 + 256 = 1792`.

### `LSTMDecoder.forward_step` — one time step
```python
h, c = state
embedded = self.dropout(self.embedding(prev_token))       # (B, d)
```
Embeds `y_{t-1}` (BOS at the first step).

```python
context, attn_weights = self.attention(h[-1], encoder_outputs, src_mask, projected_keys)
```
**Query = `h[-1]`**, the top layer's hidden state from the **previous** step (`s_{t-1}`).
This is Bahdanau-style. We have to use the previous state, because the PDF says the
context is an **input** to this step's LSTM, so it must exist before the LSTM runs.
At `t = 1`, `h[-1]` is the bridge output `h0`, so the encoder's summary drives the
first attention.

```python
lstm_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)   # (B,1,d+2h)
output, (h, c) = self.lstm(lstm_input, (h, c))
output = output.squeeze(1)                                        # (B,h) = s_t
```
We run the LSTM for one step. `unsqueeze(1)` adds the time dimension of length 1 that
`batch_first` LSTMs expect.

```python
features = torch.cat([output, context, embedded], dim=-1)          # (B, h+2h+d)
logits = self.output_projection(self.dropout(features))            # (B, V)
```
The output layer from the PDF, with dropout for regularization (`lstm_dropout`). Logits
are raw scores. `CrossEntropyLoss` applies log-softmax internally.

### `RNNSeq2Seq`
`__init__` builds the encoder and decoder from Member 1's `RNNConfig`, so every PDF
hyperparameter (`embed_size`, `hidden_size`, `encoder_bidirectional`, `num_layers`,
`lstm_dropout`) comes from one place and can be saved in checkpoints.
`enc_output_size=self.encoder.output_size` connects the two parts correctly whether the
encoder is bidirectional or not.

```python
def encode(self, src, src_lengths=None):
    src_mask = create_rnn_padding_mask(src, self.src_pad_id)
    encoder_outputs, state = self.encoder(src, src_lengths)
    return encoder_outputs, state, src_mask
```
```python
def decode_step(self, prev_token, state, encoder_outputs, src_mask, projected_keys=None):
```
These two methods are the **shared contract** from LAB3_SECTIONING §3. Member 3's
greedy and beam search call `encode` once and then `decode_step` repeatedly. They work
on both models without knowing which one they have.

### `forward` — training with teacher forcing
```python
encoder_outputs, state, src_mask = self.encode(src, src_lengths)
projected_keys = self.decoder.attention.project_keys(encoder_outputs)   # cached once
prev_token = tgt_in[:, 0]                                               # BOS
for t in range(tgt_len):
    logits, state, attn = self.decoder.forward_step(prev_token, state, encoder_outputs, src_mask, projected_keys)
    ...
    if t + 1 < tgt_len:
        use_gold  = torch.rand(batch_size, device=src.device) < teacher_forcing_ratio
        predicted = logits.argmax(dim=-1)
        prev_token = torch.where(use_gold, tgt_in[:, t + 1], predicted)
```
An RNN decoder must loop over time, because step `t` needs the state from step `t-1`.
**Teacher forcing** (Lecture 08, "Training seq2seq models") means feeding the **gold**
previous word rather than the model's own guess. For each sentence, a coin flip
decides which to use:
- ratio `1.0`: `rand ∈ [0,1)` is always `< 1`, so the input is always gold. This is the default and the fastest to train.
- ratio `0.0`: the input is always the model's own prediction, like at test time.
- `0.5`: a mix, which reduces the train/test mismatch called *exposure bias*.

`torch.stack` collects the per-step outputs into logits `(B,T,V)` and attention `(B,T,S)`.
These are the shapes the shared contract requires.

---

## S7 — `src/checkpoint.py` (Note 8)

```python
MODEL_REGISTRY = {"transformer": (TransformerSeq2Seq, TransformerConfig),
                  "rnn": (RNNSeq2Seq, RNNConfig)}
```
A name ↔ (model class, config class) table. The checkpoint stores the **name** and the
config **dict** instead of pickled Python objects, so loading can use
`weights_only=True`, which is safe.

`save_checkpoint` stores `model_type`, `config`, `model_state`, `optimizer_state`
(Adam's moment estimates, needed for a correct resume), `scheduler_state`, `epoch`,
`best_val_loss`, and `metadata` (data paths, seed, teacher forcing, clipping). It writes
to `path.tmp` and then `os.replace`s it. The rename is atomic, so if training crashes
mid-save, the previous `latest.pt` is still intact.

`load_checkpoint` puts the weights (and optionally the optimizer/scheduler state) into
objects you already built, and returns the bookkeeping. `train.py --resume` uses it.

`build_model_from_checkpoint` reads `model_type` + `config`, **rebuilds the exact
architecture**, loads the weights, and calls `eval()`. Evaluation and the live demo
don't need to remember any hyperparameters. Weight tying in the Transformer survives,
because the model is rebuilt with tying and then the weights are loaded (tested).

`CheckpointManager.save_epoch` writes `latest.pt` every epoch, plus `best.pt` whenever
val loss improves. `save_history` / `load_history` handle `history.json`.

## S7 — `src/train.py`

`perplexity(loss) = exp(loss)`: the standard language-model metric, which is the exponent of the
average per-token cross-entropy. It is capped to avoid overflow.

`model_logits` hides the one signature difference between the models: the RNN also
takes `src_lengths` (for packing) and `teacher_forcing_ratio`.

### `run_epoch` — shared by training, validation and test
```python
criterion = nn.CrossEntropyLoss(ignore_index=config.tgt_pad_id)
loss = criterion(logits.reshape(-1, V), batch.tgt_out.reshape(-1))
```
This is Lecture 08's loss `Σ_t −log P(y_t | y_<t, source)`. `ignore_index` drops PAD
targets from the loss, which the PDF requires ("excluded from the loss calculation").
`tgt_out = tgt[:, 1:]` is the input shifted by one, so position `t` is trained to
predict the **next** token.

```python
optimizer.zero_grad(); loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
optimizer.step()
```
Backpropagation through **both** encoder and decoder (Lecture 08). **Gradient
clipping** (Lecture 07: "if the norm of the gradient is greater than some threshold,
scale it down") protects the LSTMs from exploding gradients. Adam is used with the
PDF learning rate `1e-3`.

```python
n_tokens = (batch.tgt_out != pad_id).sum()
total_loss += loss.item() * n_tokens
return total_loss / total_tokens
```
`loss` is a mean over one batch's real tokens. Batches have different numbers of real
tokens, so we re-weight by count to get the true **per-token** average for the epoch.

`with torch.set_grad_enabled(training)` and `model.train(training)` mean the same
function does training (dropout on, gradients on) and evaluation (dropout off, no
gradients). Validation always uses teacher forcing `1.0`, so val loss is comparable
across epochs and across teacher-forcing settings.

### `build_config`
This starts from the PDF baseline dataclasses and overrides only the flags you pass
(every hyperparameter flag defaults to `None`, meaning "keep the PDF value"). For
example, `--hidden-size` means 32 for the Transformer and 512 for the RNN without any
special cases. BOS/EOS ids come from the **target** tokenizer because the decoder
produces target tokens. Member 3's experiment suite drives this CLI.

### `train`
1. `set_seed`: reproducible runs.
2. **Resume:** the model type, config and data paths are read **from the checkpoint**,
   so you can't accidentally resume with a different architecture. `--epochs` may be
   raised to train longer. The output folder defaults to the checkpoint's folder. Epoch
   numbering continues at `saved_epoch + 1`, and `history.json` is cut to the epochs
   before that, so nothing is duplicated.
3. Build the model, Adam, an optional `ReduceLROnPlateau` (halves the LR when val loss
   stalls), and the loss.
4. For each epoch: train → validate → (scheduler) → `latest.pt`/`best.pt` → append to
   `history.json` → print. There is optional early stopping (`--early-stopping N`).
5. At the end, reload `best.pt` and report **test** loss/perplexity (real data only).

---

## Tests (`tests/test_member2.py`) — the "Done when" criteria

| Test | Proves |
|---|---|
| `test_shapes_for_layers_and_directions` | 1 and 2 layers, bi on/off: correct shapes |
| `test_trailing_padding_does_not_change_results` | packing works: extra PAD changes nothing (outputs and final h, c) |
| `test_masking_normalisation_and_manual_reference` | weights sum to 1, PAD = 0.0, matches a scalar loop of `vᵀtanh(W1h+W2s)` |
| `test_cached_keys_give_same_result` | caching `W1·h_enc` is exact |
| `test_forward_shapes_layers_and_teacher_forcing` | TF ratios 0 / 0.5 / 1, 1 and 2 layers, backward pass, PAD columns of attention are 0 |
| `test_output_layer_uses_hidden_context_and_embedding` | output layer input is `h + 2h + d`, decoder LSTM is unidirectional, encoder is bidirectional |
| `test_decode_step_matches_teacher_forced_forward` | `encode`+`decode_step` give the same logits as `forward`, so beam search sees the same model |
| `test_overfits_tiny_synthetic_batch` | loss falls below 10% of its starting value |
| `test_save_load_restores_exact_predictions_for_both_models` | bit-exact reload for both models, weight tying kept |
| `test_train_cli_and_resume_both_models` | CLI trains both models, resume continues 1,2 → 3 |

## Commands

```bash
python -m unittest tests.test_member2 -v
python -m src.train --model rnn --synthetic --epochs 30 --batch-size 8 --output-dir checkpoints/rnn_demo
python run_member2_demo.py --ckpt checkpoints/rnn_demo/best.pt --interactive
python -m src.train --resume checkpoints/rnn_demo/latest.pt --epochs 40
# real data (adjust file names to the Drive download):
python -m src.train --model rnn --src-tok data/tokenizer_fr --tgt-tok data/tokenizer_en \
  --train-src data/train.fr --train-tgt data/train.en --val-src data/val.fr --val-tgt data/val.en \
  --test-src data/test.fr --test-tgt data/test.en --output-dir checkpoints/rnn_base
```

Known limitation: on resume, the RNG and the DataLoader shuffle order start fresh, so
a resumed run is correct but not bit-identical to an uninterrupted one.
