"""Compact End-to-End 1D-CNN with embedded normalization buffers for zero-drift ONNX export."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class PaveNet1DCNN(nn.Module):
    """Lightweight 1D-CNN fusing raw 50-sample 100 Hz vertical waveform + speed_kmh.

    Inputs:
      - waveform:  [batch, 1, 50] Float32 (gravity-free vertical acceleration in m/s^2)
      - speed_kmh: [batch, 1]     Float32 (vehicle speed in km/h)
    Output:
      - ri_class_scores: [batch, 4] Float32 raw logits (0=Smooth, 1=Moderate, 2=Rough, 3=Severe)
    """

    def __init__(self, window_size: int = 50, num_classes: int = 4) -> None:
        super().__init__()
        self.window_size = window_size
        self.register_buffer("wf_mean", torch.zeros(1, 1, 1, dtype=torch.float32))
        self.register_buffer("wf_scale", torch.ones(1, 1, 1, dtype=torch.float32))
        self.register_buffer("speed_mean", torch.zeros(1, 1, dtype=torch.float32))
        self.register_buffer("speed_scale", torch.ones(1, 1, dtype=torch.float32))

        # Receptive field reaches ~32 samples (320 ms) across the 3 blocks
        self.conv = nn.Sequential(
            nn.Conv1d(1, 12, kernel_size=7, padding=3),
            nn.BatchNorm1d(12),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 50 -> 25
            nn.Conv1d(12, 24, kernel_size=5, padding=2),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 25 -> 12
            nn.Conv1d(24, 24, kernel_size=5, padding=2),
            nn.BatchNorm1d(24),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(24 * 2 + 1, 24),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(24, num_classes),
        )

    def set_norm_stats(
        self,
        wf_mean: float,
        wf_scale: float,
        speed_mean: float,
        speed_scale: float,
    ) -> None:
        """Freeze training-split normalization inside the ONNX graph."""
        with torch.no_grad():
            self.wf_mean.fill_(float(wf_mean))
            self.wf_scale.fill_(max(float(wf_scale), 1e-6))
            self.speed_mean.fill_(float(speed_mean))
            self.speed_scale.fill_(max(float(speed_scale), 1e-6))

    def forward(self, waveform: torch.Tensor, speed_kmh: torch.Tensor) -> torch.Tensor:
        wf_norm = (waveform - self.wf_mean) / self.wf_scale
        spd_norm = (speed_kmh - self.speed_mean) / self.speed_scale

        feat = self.conv(wf_norm)
        avg_pool = feat.mean(dim=2)        # Sustained road chatter (rough stretches)
        max_pool = torch.amax(feat, dim=2) # Sharp localized spikes (potholes / manholes)
        fused = torch.cat([avg_pool, max_pool, spd_norm], dim=1)
        return self.head(fused)

    def export_norm_stats(self) -> dict[str, float]:
        return {
            "wf_mean": float(self.wf_mean.item()),
            "wf_scale": float(self.wf_scale.item()),
            "speed_mean": float(self.speed_mean.item()),
            "speed_scale": float(self.speed_scale.item()),
        }