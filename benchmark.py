"""
benchmark.py — train all model variants and produce the benchmark table + figures.

Model variants:
  A : PE=Yes, heads=1, layers=1
  B : PE=Yes, heads=4, layers=1
  C : PE=No,  heads=4, layers=1
  D : PE=Yes, heads=4, layers=2
"""

import os
import json
import torch

from data import prepare_data, get_dataloaders
from model import MiniTransformer
from train import train_model
from utils import set_seed, get_device, evaluate, plot_training_curves

DATA_DIR = "data"
SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
LR = 0.001

VARIANTS = [
    {"name": "A", "use_pos_encoding": True,  "num_heads": 1, "num_layers": 1},
    {"name": "B", "use_pos_encoding": True,  "num_heads": 4, "num_layers": 1},
    {"name": "C", "use_pos_encoding": False, "num_heads": 4, "num_layers": 1},
    {"name": "D", "use_pos_encoding": True,  "num_heads": 4, "num_layers": 2},
]


def print_table(results):
    sep = "-" * 75
    header = (
        f"{'Model':<8}{'PE':<6}{'Heads':<8}{'Layers':<8}"
        f"{'Val Acc':<10}{'Test Acc':<10}{'Time (min)':<12}{'Params'}"
    )
    print("\n" + "=" * 75)
    print("BENCHMARK RESULTS")
    print("=" * 75)
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['Model']:<8}{r['PE']:<6}{r['Heads']:<8}{r['Layers']:<8}"
            f"{r['Val Acc']:<10}{r['Test Acc']:<10}{r['Time (min)']:<12}{r['Params']:,}"
        )
    print(sep)


def run_benchmark():
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    prepare_data(DATA_DIR)

    train_loader, val_loader, test_loader = get_dataloaders(
        os.path.join(DATA_DIR, "train.json"),
        os.path.join(DATA_DIR, "val.json"),
        os.path.join(DATA_DIR, "test.json"),
        batch_size=BATCH_SIZE,
    )

    results = []
    histories = {}

    for v in VARIANTS:
        print(f"\n{'='*60}")
        print(
            f"Model {v['name']} | PE={v['use_pos_encoding']} | "
            f"Heads={v['num_heads']} | Layers={v['num_layers']}"
        )
        print("=" * 60)

        set_seed(SEED)
        model = MiniTransformer(
            vocab_size=5,
            d_model=64,
            num_heads=v["num_heads"],
            d_ff=128,
            num_layers=v["num_layers"],
            dropout=0.1,
            use_pos_encoding=v["use_pos_encoding"],
        )
        print(f"Parameters: {model.count_parameters():,}")

        history, train_time = train_model(
            model, train_loader, val_loader,
            epochs=EPOCHS, lr=LR, device=device,
        )

        test_acc = evaluate(model, test_loader, device)
        best_val_acc = max(history["val_acc"])

        results.append(
            {
                "Model": v["name"],
                "PE": "Yes" if v["use_pos_encoding"] else "No",
                "Heads": v["num_heads"],
                "Layers": v["num_layers"],
                "Val Acc": f"{best_val_acc:.4f}",
                "Test Acc": f"{test_acc:.4f}",
                "Time (min)": f"{train_time:.2f}",
                "Params": model.count_parameters(),
            }
        )
        histories[v["name"]] = history

    print_table(results)

    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to benchmark_results.json")

    plot_training_curves(histories, "training_curves.png")


if __name__ == "__main__":
    run_benchmark()
