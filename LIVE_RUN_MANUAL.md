# Lab 3 — Live Run Manual

Keep this manual open during development and the live lab discussion (**Note 9**). It tells you **which files to run, in what order, and the exact commands** both right now (Member 1 complete) and once Members 2 & 3 finish integrating.

---

## 1. Environment Setup (One-Time)

This workspace uses a project-local Python virtual environment at `.venv/` with **CPU PyTorch**, `numpy`, and `pytest` installed.

### Check environment
```bash
cd /home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3
.venv/bin/python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

### Install remaining packages (needed when using real BPE tokenizers & plots)
```bash
python3 -m pip --python .venv/bin/python install -r requirements.txt
```

> **Tip:** If you are on a different team member's machine with `python3-venv` installed:
> ```bash
> python3 -m venv .venv
> source .venv/bin/activate
> pip install -r requirements.txt
> ```

---

## 2. Dataset & BPE Tokenizers Setup (For Real Training)

1. Download the dataset and French/English BPE tokenizers from the course link in the Lab 3 PDF:
   `https://drive.google.com/drive/folders/1DUIB2dSLI2sNieaIqi54biB27IUUbFBh?usp=sharing`
2. Place them under `data/` (example layout — adjust filenames to match the Drive archive):
   ```text
   Lab3/data/
   ├── train.fr   / train.en       (or train.csv / train.json / train.jsonl)
   ├── val.fr     / val.en         (or val.csv)
   ├── test.fr    / test.en        (or test.csv)
   ├── tokenizer_fr/               (directory or single tokenizer_fr.json)
   └── tokenizer_en/               (directory or single tokenizer_en.json)
   ```
   `src/data.py` automatically handles **`.txt` pairs**, **`.csv`**, **`.tsv`**, **`.json`**, and **`.jsonl`**, and handles both **tokenizer directories** and **single `.json` tokenizer files**.

---

## 3. Running Member 1 Live Right Now (Ready Immediately!)

### A. Run all unit & guideline compliance tests
Verifies Note 1 (`transformers` only for tokenization), Note 2 (no built-in MHA/SDPA), Part 1 Mods 1–3 (learned pos emb, no dropout, weight tying), masks, causal/padding invariance, and training convergence:
```bash
.venv/bin/python -m pytest tests/test_member1.py -v
```
*(Fallback without pytest: `.venv/bin/python -m unittest tests/test_member1.py -v`)*

### B. Run offline smoke demo (no Drive download required)
Trains Member 1's custom Transformer on 32 synthetic French→English pairs in a few seconds, prints parameter count, weight-tying status, attention tensor shapes, loss/perplexity curve, and sample translations:
```bash
.venv/bin/python run_member1_demo.py --synthetic --epochs 60
```

### C. Run live interactive demo (type French sentences yourself!)
```bash
.venv/bin/python run_member1_demo.py --synthetic --epochs 80 --interactive
```
Try typing sentences like:
- `bonjour le monde .`
- `le chat dort sur le lit .`
- `ou est la gare ?`
Type `quit` or press Enter on an empty line to exit.

### D. Run Member 1 smoke check on the REAL course dataset & BPE tokenizers
Once files are placed in `data/` (replace filenames to match your Drive download):
```bash
# Example if dataset is paired .fr / .en text files:
.venv/bin/python run_member1_demo.py \
  --src-tok data/tokenizer_fr \
  --tgt-tok data/tokenizer_en \
  --train-src data/train.fr \
  --train-tgt data/train.en \
  --max-train-samples 200 \
  --batch-size 32 \
  --epochs 3 \
  --interactive

# Example if dataset is a single CSV file and single .json tokenizers:
.venv/bin/python run_member1_demo.py \
  --src-tok data/tokenizer_fr.json \
  --tgt-tok data/tokenizer_en.json \
  --train-src data/train.csv \
  --max-train-samples 200 \
  --epochs 3 \
  --interactive
```

### Key files you can point to during Member 1's discussion
- Baseline params & validation: [src/config.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/config.py)
- BPE loading, dynamic padding & masks: [src/data.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/data.py)
- Vectorized Multi-Head Attention: [src/transformer/attention.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/transformer/attention.py)
- Learned pos embedding (no dropout), FFN, Add&Norm: [src/transformer/layers.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/transformer/layers.py)
- Modular stacks & weight-tied `TransformerSeq2Seq`: [src/transformer/model.py](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/src/transformer/model.py)

---

## 4. Full Team Live Pipeline (After Members 2 & 3 Complete S4–S10)

> **Status:** Commands below match the planned CLI interfaces defined in [LAB3_SECTIONING.md](file:///home/lojinesameh850/CollegeMaterial/Year4/NLP/Lab3/LAB3_SECTIONING.md). They will become runnable once Member 2 and Member 3 push their assigned files.

### Step 1 — Train both baseline models (Member 2: `src/train.py`, `src/checkpoint.py`)
```bash
# Transformer baseline (d=32, ff=128, heads=4, enc=3, dec=3, max_len=32, drop=0.1, bs=32, lr=1e-3, epochs=10)
.venv/bin/python -m src.train --model transformer --output-dir checkpoints/transformer_base

# Bi-LSTM + Additive Attention baseline (d=256, h=512, bidir=True, layers=1, drop=0.3, bs=32, lr=1e-3, epochs=10)
.venv/bin/python -m src.train --model rnn --output-dir checkpoints/rnn_base

# Resume training from a saved checkpoint (Note 8)
.venv/bin/python -m src.train --model transformer --resume checkpoints/transformer_base/latest.pt
```

### Step 2 — Evaluate with Beam Search & BLEU (Member 3: `src/evaluate.py`, `src/decode.py`)
```bash
.venv/bin/python -m src.evaluate \
  --transformer-ckpt checkpoints/transformer_base/best.pt \
  --rnn-ckpt checkpoints/rnn_base/best.pt \
  --beam-sizes 1 3 5 \
  --output outputs/eval_results.json
```

### Step 3 — Generate attention heatmaps & loss curves (Member 3: `src/visualize.py`)
```bash
.venv/bin/python -m src.visualize \
  --transformer-ckpt checkpoints/transformer_base/best.pt \
  --rnn-ckpt checkpoints/rnn_base/best.pt \
  --sentence "le chat dort sur le lit ." \
  --output-dir outputs/figures
```

### Step 4 — Run hyperparameter experiments (Member 3: `src/experiments.py`)
```bash
.venv/bin/python -m src.experiments --output-dir outputs/experiments
```

### Step 5 — Live interactive translation during discussion (Member 3: `translate_live.py`)
```bash
# Side-by-side live comparison (Transformer vs RNN, greedy vs beam search)
.venv/bin/python translate_live.py \
  --transformer-ckpt checkpoints/transformer_base/best.pt \
  --rnn-ckpt checkpoints/rnn_base/best.pt \
  --beam-size 3 \
  --compare

# Single one-shot translation (e.g., if TA hands you a sentence)
.venv/bin/python translate_live.py \
  --transformer-ckpt checkpoints/transformer_base/best.pt \
  --text "bonjour comment allez vous ?" \
  --beam-size 3 \
  --save-attn outputs/figures/live_attn.png
```

---

## 5. Live Discussion Troubleshooting Checklist

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | Always invoke `.venv/bin/python` instead of plain `python3` |
| `ValueError: Input sequence length (X) exceeds max_sequence_length` | Ensure input goes through `encode_with_bounds()` or increase `--max-len` (must match checkpoint config!) |
| `FileNotFoundError: Tokenizer path not found` | Check `--src-tok` / `--tgt-tok` paths under `data/` |
| `ValueError: hidden_size must be divisible by num_attention_heads` | Pick `hidden_size` divisible by `heads` (e.g., `32 / 4`, `64 / 4`, `128 / 8`) |
| `NaN` loss during live tuning | Lower `--lr` (e.g., `5e-4`), verify `pad_id` matches tokenizer's pad token, keep gradient clipping at `1.0` |
| Slow CPU run during discussion | Use pre-saved `best.pt` checkpoints (never retrain live unless asked) or pass `--epochs 5 --max-train-samples 200` for quick demos |
| Out-of-vocabulary words in `--synthetic` mode | Synthetic tokenizer only knows the 32 demo sentences; use real BPE tokenizers for arbitrary French text |
