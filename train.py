import time
import argparse
import torch
import torch.nn as nn

from data import prepare_data, get_dataloaders
from model import MiniTransformer
from utils import set_seed, get_device, evaluate, plot_training_curves

DATA_DIR = "data"
SEED = 42


def train_model(model, train_loader, val_loader, epochs=15, lr=0.001, device="cpu"):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_acc": []}
    start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for seqs, lengths, labels in train_loader:
            seqs, labels = seqs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(seqs)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_acc = evaluate(model, val_loader, device)
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch+1:02d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

    train_time = (time.time() - start) / 60
    return history, train_time


def main():
    parser = argparse.ArgumentParser(description="Train a single MiniTransformer variant")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--d_ff", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no_pos_encoding", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    prepare_data(DATA_DIR)
    train_loader, val_loader, test_loader = get_dataloaders(
        f"{DATA_DIR}/train.json",
        f"{DATA_DIR}/val.json",
        f"{DATA_DIR}/test.json",
        batch_size=args.batch_size,
    )

    model = MiniTransformer(
        vocab_size=5,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_pos_encoding=not args.no_pos_encoding,
    )

    print(f"\nModel parameters: {model.count_parameters():,}")
    print(f"Positional encoding: {not args.no_pos_encoding}")
    print(f"Heads: {args.num_heads} | Layers: {args.num_layers}\n")

    history, train_time = train_model(
        model, train_loader, val_loader,
        epochs=args.epochs, lr=args.lr, device=device,
    )

    test_acc = evaluate(model, test_loader, device)
    val_acc = max(history["val_acc"])

    print(f"\nBest Val Acc: {val_acc:.4f}")
    print(f"Test Acc:     {test_acc:.4f}")
    print(f"Train Time:   {train_time:.2f} min")

    plot_training_curves({"model": history})


if __name__ == "__main__":
    main()
