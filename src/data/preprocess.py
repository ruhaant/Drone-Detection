"""
Convert raw audio to mel spectrogram tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

try:
    import librosa
except ImportError:
    librosa = None


@dataclass
class AudioToMelConfig:
    """Parameters for audio to mel spectrogram from config"""

    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    fmin: float = 0.0
    fmax: float | None = 11025.0  
    duration_sec: float = 2.0
    mel_height: int = 128
    mel_width: int = 128

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AudioToMelConfig":
        data = d.get("data", d)
        return cls(
            sample_rate=data.get("sample_rate", 22050),
            n_fft=data.get("n_fft", 2048),
            hop_length=data.get("hop_length", 512),
            n_mels=data.get("n_mels", 128),
            fmin=data.get("fmin", 0.0),
            fmax=data.get("fmax", 11025.0),
            duration_sec=data.get("duration_sec", 2.0),
            mel_height=data.get("mel_shape", [128, 128])[0],
            mel_width=data.get("mel_shape", [128, 128])[1],
        )


def _resample_if_needed(y: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    if sr == target_sr:
        return y, sr
    if librosa is None:
        raise ImportError("librosa miss")
    y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y, target_sr


def _trim_or_pad(y: np.ndarray, length: int) -> np.ndarray:
    if len(y) >= length:
        return y[:length]
    return np.pad(y, (0, length - len(y)), mode="constant", constant_values=0)


def audio_to_mel(
    y: np.ndarray,
    sr: int,
    config: AudioToMelConfig | None = None,
    to_tensor: bool = True,
    device: torch.device | None = None,
) -> np.ndarray | torch.Tensor:
    """
    Convert raw audio to mel spectrogram of 128x128.
    resample - trim/pad to fixed duration - mel - resize to (H, W).

    Args:
        y: 1D float audio (any length).
        sr: Sample rate of y.
        config: Mel and shape settings.
        to_tensor: torch.Tensor (1, H, W);

    Returns:
        Mel spectrogram as (1, H, W) tensor, prepped for CNN.
    """
    if librosa is None:
        raise ImportError("")
    cfg = config or AudioToMelConfig()
    y, sr = _resample_if_needed(y, sr, cfg.sample_rate)
    n_samples = int(cfg.duration_sec * cfg.sample_rate)
    y = _trim_or_pad(y, n_samples)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
    )
    # log scale 
    mel = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    # normalise
    mel_min, mel_max = mel.min(), mel.max()
    if mel_max > mel_min:
        mel = (mel - mel_min) / (mel_max - mel_min)
    else:
        mel = np.zeros_like(mel)

    # Resize to fixed 128x128 shape 
    if mel.shape[0] != cfg.mel_height or mel.shape[1] != cfg.mel_width:
        mel = librosa.util.fix_length(mel, size=cfg.mel_width, axis=1)
        if mel.shape[0] != cfg.mel_height:
            import scipy.ndimage as ndi
            zoom = (cfg.mel_height / mel.shape[0], cfg.mel_width / mel.shape[1])
            mel = ndi.zoom(mel, zoom, order=1)

    if not to_tensor:
        return mel.astype(np.float32)

    x = torch.from_numpy(mel.astype(np.float32)).unsqueeze(0)  # (1, H, W)
    if device is not None:
        x = x.to(device)
    return x


def mel_to_tensor(mel: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """Convert other type of mel numpy array to relevant shape (1, H, W) tensor."""
    t = torch.from_numpy(mel.astype(np.float32)).unsqueeze(0)
    if device is not None:
        t = t.to(device)
    return t
