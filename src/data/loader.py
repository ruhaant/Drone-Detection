"""
Load raw audio and discover dataset (drone vs. noise) from CSV.
"""

from __future__ import annotations

from pathlib import Path
import csv

import numpy as np
import soundfile as sf

LABEL_NOISE = 0
LABEL_DRONE = 1


def load_audio(path: str | Path, mono: bool = True) -> tuple[np.ndarray, int]:
    """
    Load WAV file and return samples and sample rate.

    Args:
        path: Path to WAV file.
        mono: If True, convert to mono by averaging channels.

    Returns:
        (y, sr): float32 array, sample rate.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1 and mono:
        y = y.mean(axis=1)
    return y, sr


def discover_dataset(csv_path: str | Path) -> list[tuple[Path, int]]:
    """
    Read mapped.csv and return list of paths with labels.
    CSV columns: file_path, binary labels (0=noise, 1=drone).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    pairs: list[tuple[Path, int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fp = Path(row["file_path"])
            label = int(row["label"])
            pairs.append((fp, label))
    return pairs