"""
Audio-level augmentation for robustness to noise (low SNR).
Apply to raw audio before mel; mimics battlefield / urban conditions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import librosa
except ImportError:
    librosa = None


@dataclass
class AugmentConfig:
    """Audio augmentation"""
    pitch_shift_semitones: tuple[float, float] = (-2.0, 2.0)
    time_stretch_range: tuple[float, float] = (0.9, 1.1)
    volume_scale_range: tuple[float, float] = (0.7, 1.2)
    echo_prob: float = 0.3
    echo_delay_ms: tuple[float, float] = (50.0, 150.0)
    echo_decay: float = 0.3

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AugmentConfig":
        a = d.get("augmentation", d)

        def pair(k: str, default: tuple[float, float]) -> tuple[float, float]:
            v = a.get(k, default)
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                return (float(v[0]), float(v[1]))
            return default

        return cls(
            pitch_shift_semitones=pair("pitch_shift_semitones", (-2.0, 2.0)),
            time_stretch_range=pair("time_stretch_range", (0.9, 1.1)),
            volume_scale_range=pair("volume_scale_range", (0.7, 1.2)),
            echo_prob=float(a.get("echo_prob", 0.3)),
            echo_delay_ms=pair("echo_delay_ms", (50.0, 150.0)),
            echo_decay=float(a.get("echo_decay", 0.3)),
        )


class AudioAugmenter:
    """
    Apply random augmentation to raw audio: pitch, time stretch, volume, echo.
    """

    def __init__(self, config: AugmentConfig | None = None):
        self.config = config or AugmentConfig()

    def __call__(self, y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        if librosa is None:
            return y, sr
        y = y.astype(np.float64)

        # Volume
        lo, hi = self.config.volume_scale_range
        y = y * random.uniform(lo, hi)

        # Time stretch
        lo, hi = self.config.time_stretch_range
        rate = random.uniform(lo, hi)
        y = librosa.effects.time_stretch(y, rate=rate)

        # Pitch shift
        lo, hi = self.config.pitch_shift_semitones
        n_steps = random.uniform(lo, hi)
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)

        # Echo
        if random.random() < self.config.echo_prob:
            delay_ms = random.uniform(*self.config.echo_delay_ms)
            delay_samples = int(sr * delay_ms / 1000)
            echo = np.zeros(len(y) + delay_samples, dtype=y.dtype)
            echo[: len(y)] = y
            echo[delay_samples : delay_samples + len(y)] += self.config.echo_decay * y
            y = echo[: len(y)] if len(echo) >= len(y) else np.pad(echo, (0, len(y) - len(echo)))

        return y.astype(np.float32), sr


def build_audio_augmenter(config: dict[str, Any]) -> AudioAugmenter:
    """Build augmenter from config (pitch, time stretch, volume, echo)."""
    return AudioAugmenter(config=AugmentConfig.from_dict(config))
