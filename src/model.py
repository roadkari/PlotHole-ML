"""Shallow edge MLP with embedded StandardScaler buffers for zero-drift ONNX export."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class PavementClassifier(nn.Module):
    """Lightweight MLP (in_features -> 16 -> 4) emitting raw Float32 logits."""

    def __init__(
        self,
        in_features: int = 5,
        hidden_dim: int = 16,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.register_buffer("feat_mean", torch.zeros(in_features, dtype=torch.float32))
        self.register_buffer("feat_scale", torch.ones(in_features, dtype=torch.float32))

        self.hidden = nn.Linear(in_features, hidden_dim)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_dim, num_classes)

    def set_scaler_stats(self, mean: np.ndarray, scale: np.ndarray) -> None:
        """Freeze training-split mean and std inside the model graph."""
        safe_scale = np.where(scale < 1e-8, 1.0, scale)
        with torch.no_grad():
            self.feat_mean.copy_(torch.tensor(mean, dtype=torch.float32))
            self.feat_scale.copy_(torch.tensor(safe_scale, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Standardization executes inside ONNX so Android passes raw physical features
        x_norm = (x - self.feat_mean) / self.feat_scale
        h = self.relu(self.hidden(x_norm))
        return self.output(h)