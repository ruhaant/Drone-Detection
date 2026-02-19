"""
Training loop: train, checkpoint, potential early stop.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from ..data.dataset import DroneNoiseDataset
from ..data.loader import discover_dataset
from ..data.preprocess import AudioToMelConfig
from ..models.cnn import DroneNoiseCNN


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    log_interval: int = 10,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
        if log_interval and (i + 1) % log_interval == 0:
            print(f"  batch {i+1}/{len(loader)} loss={loss.item():.4f}")
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return total_loss / max(len(loader), 1), correct / max(total, 1)


def run_training(
    config: dict[str, Any],
    csv_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Path:
    """
    Returns path to best checkpoint.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # config
    mel_config = AudioToMelConfig.from_dict(config)
    pairs = discover_dataset(csv_path=csv_path)
    if not pairs:
        raise FileNotFoundError(
            "No audio."
        )

    # split
    n_val = max(1, int(len(pairs) * val_ratio))
    n_train = len(pairs) - n_val
    train_pairs, val_pairs = random_split(pairs, [n_train, n_val])
    train_pairs = [pairs[i] for i in train_pairs.indices]
    val_pairs = [pairs[i] for i in val_pairs.indices]


    train_ds = DroneNoiseDataset(train_pairs, config=mel_config)

    val_ds = DroneNoiseDataset(val_pairs, config=mel_config)

    t_cfg = config.get("training", config)
    batch_size = t_cfg.get("batch_size", 32)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = DroneNoiseCNN.from_config(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg.get("learning_rate", 1e-3),
        weight_decay=t_cfg.get("weight_decay", 1e-4),
    )
    criterion = nn.CrossEntropyLoss()

    checkpoint_dir = Path(t_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_ckpt = checkpoint_dir / "best.pt"
    patience = t_cfg.get("early_stopping_patience", 10)
    patience_left = patience
    log_interval = t_cfg.get("log_interval", 10)
    epochs = t_cfg.get("epochs", 50)

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, log_interval=log_interval
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch+1}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "config": config,
                },
                best_ckpt,
            )
            patience_left = patience
        else:
            patience_left -= 1
        if patience_left <= 0:
            print(f"Early stopping right before epoch {epoch+1}")
            break

    return best_ckpt
