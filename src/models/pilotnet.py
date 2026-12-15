"""NVIDIA 2016 (Bojarski et al.) CNN: 5 conv + 3 FC -> steering.

Split into `features` (image encoder) and `head` (steering output) so v0.3 can move the head
into a PPO policy mean. Input: uint8 YUV (B, 66, 200, 3); normalised inside.
"""
import torch
from torch import nn


class PilotNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2), nn.ELU(),
            nn.Conv2d(24, 36, 5, stride=2), nn.ELU(),
            nn.Conv2d(36, 48, 5, stride=2), nn.ELU(),
            nn.Conv2d(48, 64, 3), nn.ELU(),
            nn.Conv2d(64, 64, 3), nn.ELU(),
            nn.Flatten(),                       # 64 x 1 x 18 = 1152
        )
        self.head = nn.Sequential(
            nn.Linear(1152, 100), nn.ELU(),
            nn.Linear(100, 50), nn.ELU(),
            nn.Linear(50, 10), nn.ELU(),
            nn.Linear(10, 1),
        )

    def forward(self, x_uint8_hwc: torch.Tensor) -> torch.Tensor:
        x = x_uint8_hwc.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return self.head(self.features(x)).squeeze(-1)
