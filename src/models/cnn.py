"""
CNN for mel spectrogram (128×128)
Architecture: Conv - ReLU - MaxPool × 3 - Dense - Dropout - logits.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class DroneNoiseCNN(nn.Module):
    """
    Binary classifier: input (B, 1, 128, 128) mel to logits (B, 2).
    """

    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 2,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes

        # Block 1: 128x128 -> 64x64
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)  # 128 -> 64

        # Block 2: 64x64 -> 32x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)  # 64 -> 32

        # Block 3: 32x32 -> 16x16
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)  # 32 -> 16

        # 16*16*128 = 32768
        self.fc_in_features = 128 * 16 * 16
        self.fc = nn.Linear(self.fc_in_features, 128)
        self.dropout = nn.Dropout(p=dropout)
        self.fc_out = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 128, 128)
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))   # B, 32, 64, 64
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))   # B, 64, 32, 32
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))   # B, 128, 16, 16
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc(x))
        x = self.dropout(x)
        return self.fc_out(x)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DroneNoiseCNN":
        m = config.get("model", config)
        return cls(
            input_channels=1,
            num_classes=m.get("num_classes", 2),
            dropout=m.get("dropout", 0.4),
        )
