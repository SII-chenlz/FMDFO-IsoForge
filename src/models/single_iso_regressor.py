from __future__ import annotations

import torch
import torch.nn as nn

from src.data.mesh_ops import construct_mesh_operators
from src.models.poissonnet import PoissonMeshEncoder


class SingleIsoPoissonRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        readout_hidden_dim: int = 128,
        mesh_ops_backend: str = "auto",
        config: dict | None = None,
    ):
        super().__init__()
        config = {} if config is None else dict(config)
        self.encoder = PoissonMeshEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            config=config,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, readout_hidden_dim),
            nn.GELU(),
            nn.Linear(readout_hidden_dim, 1),
        )
        self.mesh_ops_backend = mesh_ops_backend

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = batch["x"]
        verts = batch["verts"]
        faces = batch["faces"]
        ops = construct_mesh_operators(verts, faces, backend=self.mesh_ops_backend, high_precision=True)
        enc = self.encoder(
            x=x,
            M=ops.M.to(x.device),
            G=ops.G.to(x.device),
            solvers=ops.solvers,
            faces=faces,
            vertex_mass=ops.vertex_mass.to(x.device),
        )
        pred = self.head(enc["embedding"]).squeeze(-1)
        return {"pred": pred, "embedding": enc["embedding"], "vertex_features": enc["vertex_features"]}
