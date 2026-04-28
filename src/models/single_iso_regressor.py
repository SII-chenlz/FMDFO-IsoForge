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
        self.atom_pool_alpha = float(config.get("atom_pool_alpha", 4.0))
        self.use_atom_type_embedding = bool(config.get("use_atom_type_embedding", True))
        self.encoder = PoissonMeshEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            config=config,
        )
        if self.use_atom_type_embedding:
            self.atom_type_embedding = nn.Embedding(int(config.get("max_atomic_number", 100)) + 1, hidden_dim)
        else:
            self.atom_type_embedding = None
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, readout_hidden_dim),
            nn.GELU(),
            nn.Linear(readout_hidden_dim, 1),
        )
        self.mesh_ops_backend = mesh_ops_backend

    def atom_centered_pool(
        self,
        vertex_features: torch.Tensor,
        verts: torch.Tensor,
        vertex_mass: torch.Tensor,
        atom_coords: torch.Tensor,
        atom_types: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        distances = torch.cdist(verts, atom_coords)  # (B, V, A)
        assign = torch.softmax(-self.atom_pool_alpha * distances, dim=-1)
        weights = assign * vertex_mass.unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1e-12)  # (B, A)
        atom_embeddings = torch.einsum("bva,bvd->bad", weights, vertex_features) / denom.unsqueeze(-1)
        if self.atom_type_embedding is not None:
            atom_types = atom_types.clamp(min=0, max=self.atom_type_embedding.num_embeddings - 1)
            atom_embeddings = atom_embeddings + self.atom_type_embedding(atom_types)
        molecule_embedding = atom_embeddings.sum(dim=1)
        return {
            "atom_embeddings": atom_embeddings,
            "atom_assignment": assign,
            "embedding": molecule_embedding,
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = batch["x"]
        verts = batch["verts"]
        faces = batch["faces"]
        atom_coords = batch["atom_coords"]
        atom_types = batch["atom_types"]
        ops = construct_mesh_operators(verts, faces, backend=self.mesh_ops_backend, high_precision=True)
        vertex_mass = ops.vertex_mass.to(x.device)
        enc = self.encoder(
            x=x,
            M=ops.M.to(x.device),
            G=ops.G.to(x.device),
            solvers=ops.solvers,
            faces=faces,
            vertex_mass=vertex_mass,
        )
        pooled = self.atom_centered_pool(
            vertex_features=enc["vertex_features"],
            verts=verts,
            vertex_mass=vertex_mass,
            atom_coords=atom_coords,
            atom_types=atom_types,
        )
        pred = self.head(pooled["embedding"]).squeeze(-1)
        return {
            "pred": pred,
            "embedding": pooled["embedding"],
            "atom_embeddings": pooled["atom_embeddings"],
            "atom_assignment": pooled["atom_assignment"],
            "surface_embedding": enc["embedding"],
            "vertex_features": enc["vertex_features"],
        }
