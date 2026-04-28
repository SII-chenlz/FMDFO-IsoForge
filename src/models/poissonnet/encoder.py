from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import PoissonBlock
from .common import area_weighted_mean


class PoissonMeshEncoder(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 128, num_blocks: int = 4, config: dict | None = None):
        super().__init__()
        config = {} if config is None else dict(config)
        self.proj_in = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([PoissonBlock(hidden_dim, config) for _ in range(num_blocks)])
        self.hidden_dim = hidden_dim

    def forward(
        self,
        x: torch.Tensor,
        M: torch.Tensor,
        G: torch.Tensor,
        solvers: list[object],
        faces: torch.Tensor,
        vertex_mass: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h = self.proj_in(x)
        for block in self.blocks:
            h = block(h, M=M, G=G, solvers=solvers, faces=faces, vertex_mass=vertex_mass)
        emb = area_weighted_mean(h, vertex_mass)
        return {"vertex_features": h, "embedding": emb}
