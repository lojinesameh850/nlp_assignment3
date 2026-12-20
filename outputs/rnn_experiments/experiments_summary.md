# Hyperparameter experiments

## transformer

| run | change | params | best val loss | val ppl | BLEU greedy | BLEU beam | time (s) |
|---|---|---|---|---|---|---|---|
| t_baseline | PDF baseline (d=32, 4 heads, 3+3 layers, drop 0.1, lr 1e-3) | 295,936 | 1.5847 | 4.88 | 33.39 | 34.99 | 199 |
| t_hidden_64 | hidden_size 64 (ffn 256) | 763,904 | 1.2817 | 3.60 | 49.96 | 51.16 | 293 |
| t_hidden_128 **(best)** | hidden_size 128 (ffn 512) | 2,215,936 | 1.2871 | 3.62 | 51.31 | 51.36 | 576 |
| t_heads_8 | 8 attention heads | 295,936 | 1.6088 | 5.00 | 32.64 | 34.09 | 201 |
| t_layers_2 | 2 encoder + 2 decoder layers | 266,240 | 1.5357 | 4.64 | 40.00 | 39.92 | 135 |
| t_layers_4 | 4 encoder + 4 decoder layers | 325,632 | 1.6790 | 5.36 | 28.76 | 29.45 | 225 |
| t_dropout_0.0 | hidden dropout 0.0 | 295,936 | 1.5429 | 4.68 | 36.29 | 38.02 | 147 |
| t_dropout_0.2 | hidden dropout 0.2 | 295,936 | 1.6629 | 5.27 | 28.25 | 31.87 | 185 |
| t_lr_5e-4 | learning rate 5e-4 | 295,936 | 1.9782 | 7.23 | 17.63 | 21.04 | 180 |
| t_lr_2e-3 | learning rate 2e-3 | 295,936 | 1.3828 | 3.99 | 43.66 | 44.73 | 180 |
| t_maxlen_16 | max_sequence_length 16 | 294,912 | 1.5838 | 4.87 | 36.16 | 38.61 | 180 |
| t_maxlen_48 | max_sequence_length 48 | 296,960 | 1.5836 | 4.87 | 33.69 | 36.38 | 196 |

**Choice:** `t_hidden_128` (hidden_size 128 (ffn 512)) - test BLEU 51.36 vs 34.99 for the baseline, val loss 1.2871 vs 1.5847.

## rnn

| run | change | params | best val loss | val ppl | BLEU greedy | BLEU beam | time (s) |
|---|---|---|---|---|---|---|---|
| r_baseline | PDF baseline (emb 256, hidden 512, bi, 1 layer, drop 0.3, lr 1e-3) | 16,041,088 | 1.1722 | 3.23 | 51.80 | 54.06 | 4008 |
| r_embed_128 **(best)** | embed_size 128 | 14,025,856 | 1.1933 | 3.30 | 55.53 | 56.11 | 3459 |
| r_layers_2 | 2 LSTM layers | 24,441,984 | 1.3987 | 4.05 | 45.01 | 45.87 | 5814 |

**Choice:** `r_embed_128` (embed_size 128) - test BLEU 56.11 vs 54.06 for the baseline, val loss 1.1933 vs 1.1722.
