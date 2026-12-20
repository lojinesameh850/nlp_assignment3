# Transformer Hyperparameter Experiment Summary


| Run | Parameter Change | Params | Best Ep | Train @ Best | Best Val Loss | Val PPL | Gap @ Last Ep | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `t_baseline` | PDF baseline (d=32, ff=128, heads=4, enc=3, dec=3, max_len=32, drop=0.1, bs=32, lr=1e-3, epochs=10) | 295,936 | 10 | 1.3239 | 1.5835 | 4.87 | +0.2596 | 109 |
| `t_hidden_64` | hidden_size=64, intermediate_size=256 (4x) | 763,904 | 10 | 0.7544 | 1.3045 | 3.69 | +0.5501 | 128 |
| `t_hidden_128` **(best)** | hidden_size=128, intermediate_size=512 (4x) | 2,215,936 | 9 | 0.6913 | 1.3014 | 3.67 | +0.7429 | 249 |
| `t_heads_8` | num_attention_heads=8 (head_dim=4) | 295,936 | 10 | 1.3288 | 1.6161 | 5.03 | +0.2874 | 118 |
| `t_layers_2` | num_encoder_layers=2, num_decoder_layers=2 | 266,240 | 10 | 1.1571 | 1.4937 | 4.45 | +0.3366 | 101 |
| `t_layers_4` | num_encoder_layers=4, num_decoder_layers=4 | 325,632 | 10 | 1.4652 | 1.6851 | 5.39 | +0.2199 | 60 |
| `t_dropout_0.0` | hidden_dropout_prob=0.0 | 295,936 | 10 | 1.0130 | 1.5414 | 4.67 | +0.5284 | 127 |
| `t_dropout_0.2` | hidden_dropout_prob=0.2 | 295,936 | 10 | 1.5460 | 1.7150 | 5.56 | +0.1690 | 129 |
| `t_lr_5e-4` | learning_rate=5e-4 | 295,936 | 10 | 1.8807 | 1.9724 | 7.19 | +0.0917 | 99 |
| `t_lr_2e-3` | learning_rate=2e-3 | 295,936 | 10 | 0.9391 | 1.4602 | 4.31 | +0.5211 | 94 |
| `t_maxlen_16` | max_sequence_length=16 | 294,912 | 10 | 1.2652 | 1.5566 | 4.74 | +0.2914 | 108 |
| `t_maxlen_48` | max_sequence_length=48 | 296,960 | 10 | 1.3031 | 1.5906 | 4.91 | +0.2875 | 139 |

