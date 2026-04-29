from __future__ import annotations

import math

import torch
import torch.nn as nn


class SharedDynamicsBases(nn.Module):
    def __init__(self, hidden_dim: int, num_bases: int = 8):
        super().__init__()
        scale = 1.0 / math.sqrt(max(hidden_dim, 1))
        self.bases = nn.Parameter(scale * torch.randn(num_bases, hidden_dim, hidden_dim))

    def forward(self, h: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
        if h.shape[0] != controls.shape[0]:
            raise ValueError(f"h and controls must have matching interval count, got {h.shape[0]} and {controls.shape[0]}.")
        if controls.shape[-1] != self.bases.shape[0]:
            raise ValueError(f"controls last dim must match num_bases={self.bases.shape[0]}, got {controls.shape[-1]}.")
        basis_outputs = torch.einsum("kh,rhd->krd", h, self.bases)
        return (basis_outputs * controls.unsqueeze(-1)).sum(dim=1)
