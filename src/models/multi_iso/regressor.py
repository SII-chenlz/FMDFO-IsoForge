from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.data.mesh_ops import construct_mesh_operators
from src.models.poissonnet import PoissonMeshEncoder

from .aggregation import CoareaAggregator
from .component_pooling import component_weighted_pool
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

    def _encode_component(self, component: dict[str, Any]) -> torch.Tensor:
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
        return enc["embedding"].squeeze(0)

    def _encode_layer(self, layer: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        component_embeddings = []
        component_weights = []
        for component in layer["components"]:
            component_embeddings.append(self._encode_component(component))
            surface_area = component["surface_area"]
            if not torch.is_tensor(surface_area):
                surface_area = torch.tensor(float(surface_area), dtype=torch.float32)
            component_weights.append(surface_area.to(self.device).float())
        return component_weighted_pool(component_embeddings, component_weights)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        layers = batch["layers"]
        if len(layers) == 0:
            raise ValueError("batch must contain at least one layer.")

        layer_embeddings = []
        component_weights = []
        for layer in layers:
            h_layer, comp_weights = self._encode_layer(layer)
            layer_embeddings.append(h_layer)
            component_weights.append(comp_weights)
        h_layers = torch.stack(layer_embeddings, dim=0)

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
            "component_weights": component_weights,
        }
