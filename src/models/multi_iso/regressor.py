from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.data.mesh_ops import construct_mesh_operators
from src.models.poissonnet import PoissonMeshEncoder

from .aggregation import CoareaAggregator
from .atom_pooling import atom_centered_surface_pool, atom_mean_pool
from .dynamics import SharedDynamicsBases
from .interlayer import ControlEncoder, build_interlayer_features, interlayer_feature_dim


class MultiIsoDynamicsRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 128,
        num_blocks: int = 4,
        num_dynamics_bases: int = 8,
        control_hidden_dim: int = 64,
        aggregation_dim: int = 128,
        readout_hidden_dim: int = 128,
        mesh_ops_backend: str = "auto",
        config: dict | None = None,
    ):
        super().__init__()
        config = {} if config is None else dict(config)
        self.atom_pool_sigma = float(config.get("atom_pool_sigma", 1.5))
        self.encoder = PoissonMeshEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            config=config,
        )
        self.control_encoder = ControlEncoder(
            input_dim=interlayer_feature_dim(),
            num_bases=num_dynamics_bases,
            hidden_dim=control_hidden_dim,
        )
        self.dynamics = SharedDynamicsBases(hidden_dim=hidden_dim, num_bases=num_dynamics_bases)
        self.aggregator = CoareaAggregator(
            hidden_dim=hidden_dim,
            control_dim=num_dynamics_bases,
            output_dim=aggregation_dim,
            weight_mode=str(config.get("weight_mode", "electron_mass")),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * aggregation_dim, readout_hidden_dim),
            nn.GELU(),
            nn.Linear(readout_hidden_dim, 1),
        )
        self.mesh_ops_backend = mesh_ops_backend
        self.hidden_dim = hidden_dim

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _encode_component(self, component: dict[str, Any]) -> dict[str, torch.Tensor]:
        x = component["x"].to(self.device).float().unsqueeze(0)
        verts = component["verts"].to(self.device).float().unsqueeze(0)
        faces = component["faces"].to(self.device).long().unsqueeze(0)
        ops = construct_mesh_operators(verts, faces, backend=self.mesh_ops_backend, high_precision=True)
        enc = self.encoder(
            x=x,
            M=ops.M.to(self.device),
            G=ops.G.to(self.device),
            solvers=ops.solvers,
            faces=faces,
            vertex_mass=ops.vertex_mass.to(self.device),
        )
        return {
            "vertex_features": enc["vertex_features"].squeeze(0),
            "verts": verts.squeeze(0),
            "vertex_mass": ops.vertex_mass.to(self.device).squeeze(0),
        }

    def _encode_layer(self, layer: dict[str, Any], atom_coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        atom_coords = atom_coords.to(self.device).float()
        if atom_coords.ndim != 2 or atom_coords.shape[-1] != 3:
            raise ValueError(f"atom_coords must have shape (A, 3), got {atom_coords.shape}.")
        if atom_coords.shape[0] == 0:
            raise ValueError("atom_coords must contain at least one atom.")

        atom_numer = atom_coords.new_zeros((atom_coords.shape[0], self.hidden_dim))
        atom_denom = atom_coords.new_zeros((atom_coords.shape[0],))
        for component in layer["components"]:
            encoded = self._encode_component(component)
            atom_features, atom_weights = atom_centered_surface_pool(
                vertex_features=encoded["vertex_features"],
                verts=encoded["verts"],
                vertex_mass=encoded["vertex_mass"],
                atom_coords=atom_coords,
                sigma=self.atom_pool_sigma,
            )
            atom_numer = atom_numer + atom_features * atom_weights.unsqueeze(-1)
            atom_denom = atom_denom + atom_weights

        atom_features = atom_numer / atom_denom.clamp_min(1e-12).unsqueeze(-1)
        return atom_mean_pool(atom_features), atom_features

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        layers = batch["layers"]
        if len(layers) == 0:
            raise ValueError("batch must contain at least one layer.")
        if "atom_coords" not in batch:
            raise ValueError("batch must contain atom_coords for atom-centered layer pooling.")
        atom_coords = batch["atom_coords"]

        layer_embeddings = []
        atom_layer_embeddings = []
        for layer in layers:
            h_layer, atom_features = self._encode_layer(layer, atom_coords)
            layer_embeddings.append(h_layer)
            atom_layer_embeddings.append(atom_features)
        h_layers = torch.stack(layer_embeddings, dim=0)
        h_atoms = torch.stack(atom_layer_embeddings, dim=0)

        z = build_interlayer_features(layers, device=self.device).to(dtype=h_layers.dtype)
        controls = self.control_encoder(z)
        if h_layers.shape[0] > 1:
            dynamics_pred = self.dynamics(h_layers[:-1], controls)
            dynamics_target = h_layers[1:] - h_layers[:-1]
        else:
            dynamics_pred = h_layers.new_empty((0, self.hidden_dim))
            dynamics_target = h_layers.new_empty((0, self.hidden_dim))

        agg = self.aggregator(h_layers, controls, layers)
        pred = self.head(agg["embedding"].unsqueeze(0)).squeeze(-1)
        return {
            "pred": pred,
            "embedding": agg["embedding"].unsqueeze(0),
            "h_layers": h_layers,
            "controls": controls,
            "z": z,
            "dynamics_pred": dynamics_pred,
            "dynamics_target": dynamics_target,
            "state_weights": agg["state_weights"],
            "control_weights": agg["control_weights"],
            "state_masses": agg["state_masses"],
            "control_masses": agg["control_masses"],
            "h_atoms": h_atoms,
        }
