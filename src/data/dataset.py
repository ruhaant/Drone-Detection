"""
PyTorch Dataset
(audio path, label) to (mel tensor, label).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .loader import load_audio, discover_dataset
from .preprocess import audio_to_mel, AudioToMelConfig


class DroneNoiseDataset(Dataset):
    """
    Dataset that yields (mel_spectrogram_tensor, label) for drone vs. noise.

    - Loads audio on the fly and converts to mel with fixed length.
    """

    def __init__(
        self,
        file_label_pairs: list[tuple[Path, int]],
        config: AudioToMelConfig | None = None,
    ):
        self.pairs = file_label_pairs
        self.config = config or AudioToMelConfig()

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.pairs[idx]
        y, sr = load_audio(path, mono=True)
        mel = audio_to_mel(
            y, sr, config=self.config, to_tensor=True, device=None
        )
        return mel, label

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        config: AudioToMelConfig | None = None,
    ) -> "DroneNoiseDataset":
        pairs = discover_dataset(csv_path=csv_path)
        return cls(pairs, config=config)
