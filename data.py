import random
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

PAD = 0
TOKENS = [1, 2, 3, 4]  # A=1, B=2, C=3, D=4
MAX_LEN = 20


def compute_label(seq):
    length = len(seq)
    mid = length // 2
    first_token = seq[0]
    second_half = seq[mid:]
    return 1 if first_token in second_half else 0


def generate_sequence(min_len=6, max_len=20):
    length = random.randint(min_len, max_len)
    seq = [random.choice(TOKENS) for _ in range(length)]
    label = compute_label(seq)
    padded = seq + [PAD] * (MAX_LEN - length)
    return padded, length, label


def generate_dataset(n_samples, seed=None):
    """Generate a balanced dataset with ~50% positive and ~50% negative labels."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    target_per_class = n_samples // 2
    pos_seqs, pos_lens, neg_seqs, neg_lens = [], [], [], []

    while len(pos_seqs) < target_per_class or len(neg_seqs) < target_per_class:
        padded, length, label = generate_sequence()
        if label == 1 and len(pos_seqs) < target_per_class:
            pos_seqs.append(padded)
            pos_lens.append(length)
        elif label == 0 and len(neg_seqs) < target_per_class:
            neg_seqs.append(padded)
            neg_lens.append(length)

    sequences = pos_seqs + neg_seqs
    lengths = pos_lens + neg_lens
    labels = [1] * target_per_class + [0] * target_per_class

    # Shuffle together
    combined = list(zip(sequences, lengths, labels))
    random.shuffle(combined)
    sequences, lengths, labels = zip(*combined)

    return list(sequences), list(lengths), list(labels)


def save_dataset(path, sequences, lengths, labels):
    data = [
        {"seq": s, "len": l, "label": lb}
        for s, l, lb in zip(sequences, lengths, labels)
    ]
    with open(path, "w") as f:
        json.dump(data, f)


def load_dataset(path):
    with open(path, "r") as f:
        data = json.load(f)
    sequences = [d["seq"] for d in data]
    lengths = [d["len"] for d in data]
    labels = [d["label"] for d in data]
    return sequences, lengths, labels


class SequenceDataset(Dataset):
    def __init__(self, sequences, lengths, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.lengths[idx], self.labels[idx]


def get_dataloaders(train_path, val_path, test_path, batch_size=32):
    train_seq, train_len, train_lbl = load_dataset(train_path)
    val_seq, val_len, val_lbl = load_dataset(val_path)
    test_seq, test_len, test_lbl = load_dataset(test_path)

    train_ds = SequenceDataset(train_seq, train_len, train_lbl)
    val_ds = SequenceDataset(val_seq, val_len, val_lbl)
    test_ds = SequenceDataset(test_seq, test_len, test_lbl)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def prepare_data(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    splits = [
        ("train", 4000, 42),
        ("val", 500, 100),
        ("test", 500, 200),
    ]
    for split, n, seed in splits:
        path = os.path.join(data_dir, f"{split}.json")
        if not os.path.exists(path):
            seqs, lens, labels = generate_dataset(n, seed=seed)
            save_dataset(path, seqs, lens, labels)
            pos = sum(labels)
            print(f"Generated {split}: {n} samples | pos={pos} neg={n-pos}")
        else:
            print(f"Found existing {split} split at {path}")


if __name__ == "__main__":
    prepare_data()
    print("Data preparation complete.")
