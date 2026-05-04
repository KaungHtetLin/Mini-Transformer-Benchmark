# Mini Transformer Benchmark — CPE663 Major Assignment

A mini Transformer encoder built from scratch in PyTorch for a synthetic sequence classification task.

## Task

Given a padded token sequence, predict whether the **first non-padding token** appears again in the **second half** of the valid sequence.

- Vocabulary: `PAD=0, A=1, B=2, C=3, D=4`
- Sequence lengths: 6–20 tokens, padded to max length 20
- Label: `1` if first token appears in second half, `0` otherwise

## Project Structure

```
mini_transformer_benchmark/
├── data.py        # Dataset generation and DataLoader utilities
├── model.py       # Transformer components implemented from scratch
├── train.py       # Training loop (also usable as a CLI)
├── benchmark.py   # Runs all 4 model variants and prints results
├── utils.py       # Seed, device, evaluate, plotting helpers
└── README.md
```

## Setup

```bash
pip install torch matplotlib numpy
```

## Run Benchmark

```bash
python benchmark.py
```

This will:
1. Generate `data/train.json`, `data/val.json`, `data/test.json` if they don't exist
2. Train models A, B, C, D sequentially
3. Print the benchmark table
4. Save `benchmark_results.json` and `training_curves.png`

## Train a Single Model

```bash
# With positional encoding, 4 heads, 2 layers
python train.py --num_heads 4 --num_layers 2 --epochs 15

# Without positional encoding
python train.py --no_pos_encoding --num_heads 4
```

## Model Variants

| Model | Positional Encoding | Heads | Layers |
|-------|-------------------|-------|--------|
| A     | Yes               | 1     | 1      |
| B     | Yes               | 4     | 1      |
| C     | No                | 4     | 1      |
| D     | Yes               | 4     | 2      |

## Hyperparameters

| Parameter         | Value |
|-------------------|-------|
| Embedding dim     | 64    |
| Feed-forward dim  | 128   |
| Dropout           | 0.1   |
| Batch size        | 32    |
| Learning rate     | 0.001 |
| Epochs            | 15    |
| Optimizer         | Adam  |
| Random seed       | 42    |

## Implemented Components

- Token embedding (`nn.Embedding` with padding index)
- Sinusoidal positional encoding
- Scaled dot-product attention (manual implementation)
- Multi-head self-attention (manual split/merge heads)
- Position-wise feed-forward network
- Residual connections + layer normalization
- Transformer encoder block
- Mean pooling over non-padding tokens
- Padding mask handling

> **Note:** `torch.nn.Transformer`, `torch.nn.MultiheadAttention`, and any pretrained models are not used.
