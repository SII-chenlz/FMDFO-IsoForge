from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from src.data.mesh_ops import mesh_operators_from_cache
from src.models.poissonnet import PoissonMeshEncoder


def _layer_values(layers: list[dict], key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    values = []
    for layer in layers:
        value = layer[key]
        if not torch.is_tensor(value):
            value = torch.tensor(float(value), dtype=dtype)
        values.append(value.reshape(()).to(device=device, dtype=dtype))
    return torch.stack(values, dim=0)


def _tau_deltas_from_values(taus: torch.Tensor) -> torch.Tensor:
    if taus.numel() == 1:
        return torch.ones_like(taus)
    gaps = torch.abs(taus[:-1] - taus[1:]).clamp_min(1e-12)
    deltas = torch.empty_like(taus)
    deltas[0] = gaps[0]
    deltas[-1] = gaps[-1]
    if taus.numel() > 2:
        deltas[1:-1] = 0.5 * (gaps[:-1] + gaps[1:])
    return deltas


def _normalize_masses(masses: torch.Tensor, eps: float) -> torch.Tensor:
    masses = torch.nan_to_num(masses, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    total = masses.sum()
    if float(total.detach().cpu()) <= eps:
        return torch.full_like(masses, 1.0 / max(masses.numel(), 1))
    return masses / total.clamp_min(eps)


def compute_state_weights(
    layers: list[dict],
    weight_mode: str = "electron_mass",
    eps: float = 1e-8,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not layers:
        raise ValueError("layers must be non-empty.")
    if device is None:
        first_tau = layers[0]["tau"]
        device = first_tau.device if torch.is_tensor(first_tau) else torch.device("cpu")

    taus = _layer_values(layers, "tau", device, dtype)
    areas = _layer_values(layers, "surface_area", device, dtype)
    grads = _layer_values(layers, "mean_abs_grad_rho", device, dtype).clamp_min(eps)
    masses = areas * _tau_deltas_from_values(taus) / grads
    if weight_mode == "electron_mass":
        masses = masses * taus.abs()
    elif weight_mode != "coarea_volume":
        raise ValueError(f"Unsupported weight_mode={weight_mode!r}.")
    return _normalize_masses(masses, eps), masses


def compute_control_weights(
    layers: list[dict],
    weight_mode: str = "electron_mass",
    eps: float = 1e-8,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(layers) < 2:
        if device is None:
            device = torch.device("cpu")
        return torch.empty(0, device=device, dtype=dtype), torch.empty(0, device=device, dtype=dtype)
    if device is None:
        first_tau = layers[0]["tau"]
        device = first_tau.device if torch.is_tensor(first_tau) else torch.device("cpu")

    taus = _layer_values(layers, "tau", device, dtype)
    areas = _layer_values(layers, "surface_area", device, dtype)
    grads = _layer_values(layers, "mean_abs_grad_rho", device, dtype).clamp_min(eps)
    delta_tau = torch.abs(taus[:-1] - taus[1:]).clamp_min(eps)
    area_mid = 0.5 * (areas[:-1] + areas[1:])
    grad_mid = 0.5 * (grads[:-1] + grads[1:]).clamp_min(eps)
    masses = area_mid * delta_tau / grad_mid
    if weight_mode == "electron_mass":
        tau_mid = 0.5 * (taus[:-1].abs() + taus[1:].abs())
        masses = masses * tau_mid
    elif weight_mode != "coarea_volume":
        raise ValueError(f"Unsupported weight_mode={weight_mode!r}.")
    return _normalize_masses(masses, eps), masses


class CoareaAggregator(nn.Module):
    def __init__(self, hidden_dim: int, control_dim: int, output_dim: int = 128, weight_mode: str = "electron_mass"):
        super().__init__()
        self.weight_mode = weight_mode
        self.state_proj = nn.Sequential(nn.Linear(hidden_dim, output_dim), nn.GELU())
        self.ctrl_proj = nn.Sequential(nn.Linear(control_dim, output_dim), nn.GELU())

    def forward(
        self,
        h_layers: torch.Tensor,
        controls: torch.Tensor,
        layers: list[dict],
        state_masses_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if state_masses_override is None:
            state_weights, state_masses = compute_state_weights(
                layers,
                weight_mode=self.weight_mode,
                device=h_layers.device,
                dtype=h_layers.dtype,
            )
        else:
            state_masses = state_masses_override.to(device=h_layers.device, dtype=h_layers.dtype).reshape(-1)
            if state_masses.shape[0] != h_layers.shape[0]:
                raise ValueError(
                    "state_masses_override must have one value per layer, "
                    f"got {state_masses.shape[0]} for {h_layers.shape[0]} layers."
                )
            state_weights = _normalize_masses(state_masses, eps=1e-8)
        state_terms = self.state_proj(h_layers)
        h_state = (state_weights.unsqueeze(-1) * state_terms).sum(dim=0)

        ctrl_weights, ctrl_masses = compute_control_weights(
            layers,
            weight_mode=self.weight_mode,
            device=h_layers.device,
            dtype=h_layers.dtype,
        )
        if controls.numel() == 0:
            h_ctrl = h_state.new_zeros(h_state.shape)
        else:
            ctrl_terms = self.ctrl_proj(controls)
            h_ctrl = (ctrl_weights.unsqueeze(-1) * ctrl_terms).sum(dim=0)

        return {
            "embedding": torch.cat([h_state, h_ctrl], dim=-1),
            "h_state": h_state,
            "h_ctrl": h_ctrl,
            "state_weights": state_weights,
            "control_weights": ctrl_weights,
            "state_masses": state_masses,
            "control_masses": ctrl_masses,
        }


def _layer_scalar(layer: dict, key: str, device: torch.device | None = None) -> torch.Tensor:
    value = layer[key]
    if not torch.is_tensor(value):
        value = torch.tensor(float(value), dtype=torch.float32)
    value = value.reshape(()).float()
    if device is not None:
        value = value.to(device)
    return value


def interlayer_feature_dim() -> int:
    return 12


def build_interlayer_features(layers: list[dict], device: torch.device | None = None) -> torch.Tensor:
    if len(layers) < 2:
        return torch.empty((0, interlayer_feature_dim()), dtype=torch.float32, device=device)

    rows = []
    for left, right in zip(layers[:-1], layers[1:]):
        tau_l = _layer_scalar(left, "tau", device=device)
        tau_r = _layer_scalar(right, "tau", device=device)
        area_l = _layer_scalar(left, "surface_area", device=device)
        area_r = _layer_scalar(right, "surface_area", device=device)
        vol_l = _layer_scalar(left, "enclosed_volume", device=device)
        vol_r = _layer_scalar(right, "enclosed_volume", device=device)
        grad_l = _layer_scalar(left, "mean_abs_grad_rho", device=device)
        grad_r = _layer_scalar(right, "mean_abs_grad_rho", device=device)
        rows.append(
            torch.stack(
                [
                    tau_l,
                    tau_r,
                    tau_r - tau_l,
                    area_l,
                    area_r,
                    area_r - area_l,
                    vol_l,
                    vol_r,
                    vol_r - vol_l,
                    grad_l,
                    grad_r,
                    grad_r - grad_l,
                ]
            )
        )
    return torch.stack(rows, dim=0)


class ControlEncoder(nn.Module):
    def __init__(self, input_dim: int, num_bases: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_bases),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.numel() == 0:
            out_dim = self.net[-1].out_features
            return z.new_empty((z.shape[0], out_dim))
        scale = z.abs().mean(dim=0, keepdim=True).clamp_min(1.0)
        return self.net(z / scale)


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


def coarea_weighted_surface_pool(
    vertex_features: torch.Tensor,
    verts: torch.Tensor,
    vertex_mass: torch.Tensor,
    abs_grad_rho: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    if vertex_features.ndim != 2:
        raise ValueError(f"vertex_features must have shape (N, H), got {vertex_features.shape}.")
    if verts.ndim != 2 or verts.shape[-1] != 3:
        raise ValueError(f"verts must have shape (N, 3), got {verts.shape}.")
    if verts.shape[0] != vertex_features.shape[0]:
        raise ValueError("verts and vertex_features must have the same vertex count.")

    mass = vertex_mass.reshape(-1).to(device=vertex_features.device, dtype=vertex_features.dtype)
    grad = abs_grad_rho.reshape(-1).to(device=vertex_features.device, dtype=vertex_features.dtype)
    if mass.shape[0] != vertex_features.shape[0] or grad.shape[0] != vertex_features.shape[0]:
        raise ValueError("vertex_mass, abs_grad_rho, and vertex_features must have the same vertex count.")

    alpha = mass.clamp_min(0.0) / grad.clamp_min(eps)
    coarea_mass = alpha.sum()
    weights = alpha / coarea_mass.clamp_min(eps)
    center = weights @ verts.to(device=vertex_features.device, dtype=vertex_features.dtype)
    pooled = weights @ vertex_features
    return {
        "embedding": pooled,
        "center": center,
        "coarea_mass": coarea_mass,
        "vertex_weights": weights,
    }


class ComponentAttentionPool(nn.Module):
    def __init__(self, token_dim: int, hidden_dim: int, num_heads: int = 4, eps: float = 1e-8):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.eps = eps
        self.query = nn.Parameter(torch.randn(num_heads, self.head_dim) / math.sqrt(max(self.head_dim, 1)))
        self.key_proj = nn.Linear(token_dim, hidden_dim)
        self.value_proj = nn.Linear(token_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        component_tokens: torch.Tensor,
        component_mass: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if component_tokens.ndim != 2:
            raise ValueError(f"component_tokens must have shape (J, D), got {component_tokens.shape}.")
        if component_tokens.shape[0] == 0:
            raise ValueError("component_tokens must contain at least one component.")

        num_components = component_tokens.shape[0]
        keys = self.key_proj(component_tokens).view(num_components, self.num_heads, self.head_dim)
        values = self.value_proj(component_tokens).view(num_components, self.num_heads, self.head_dim)
        scores = (keys * self.query.unsqueeze(0)).sum(dim=-1).transpose(0, 1) / math.sqrt(self.head_dim)
        if component_mass is not None:
            mass_bias = component_mass.to(component_tokens.device, component_tokens.dtype).reshape(1, num_components)
            scores = scores + mass_bias.clamp_min(self.eps).log()
        attn = torch.softmax(scores, dim=-1)
        pooled_heads = torch.einsum("hj,jhd->hd", attn, values)
        pooled = self.out_proj(pooled_heads.reshape(-1))
        return pooled, attn.mean(dim=0)


def _normalize_component_weights(masses: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    masses = torch.nan_to_num(masses, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    total = masses.sum()
    if float(total.detach().cpu()) <= eps:
        return torch.full_like(masses, 1.0 / max(masses.numel(), 1))
    return masses / total.clamp_min(eps)


def _layer_delta_taus_from_layers(layers: list[dict], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    taus = []
    for layer in layers:
        tau = layer["tau"]
        if not torch.is_tensor(tau):
            tau = torch.tensor(float(tau), dtype=dtype)
        taus.append(tau.reshape(()).to(device=device, dtype=dtype))
    return _tau_deltas_from_values(torch.stack(taus, dim=0))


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
        self.pooling_type = str(config.get("pooling_type", "component_area_weighted"))
        if self.pooling_type not in {"component_area_weighted", "component_coarea_weighted", "component_attention"}:
            raise ValueError(f"Unsupported pooling_type={self.pooling_type!r}.")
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
        if self.pooling_type == "component_attention":
            component_token_dim = hidden_dim + 7
            self.component_token_mlp = nn.Sequential(
                nn.Linear(component_token_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.component_pool = ComponentAttentionPool(
                token_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_heads=int(config.get("component_attention_heads", 4)),
            )
        else:
            self.component_token_mlp = None
            self.component_pool = None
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
        self.use_projected_layer_latent = bool(config.get("use_projected_layer_latent", True))
        self.use_component_layer_masses = bool(config.get("use_component_layer_masses", True))
        self.layer_projector = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _encode_component(self, component: dict[str, Any]) -> dict[str, torch.Tensor]:
        x = component["x"].to(self.device).float().unsqueeze(0)
        verts = component["verts"].to(self.device).float().unsqueeze(0)
        faces = component["faces"].to(self.device).long().unsqueeze(0)
        cached_ops = component.get("mesh_ops")
        if cached_ops is None:
            raise ValueError("component is missing cached mesh_ops; re-run preprocessing with --cache-mesh-ops.")
        ops = mesh_operators_from_cache(
            cached_ops,
            device=self.device,
            dtype=x.dtype,
            backend=self.mesh_ops_backend,
        )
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

    def _component_abs_grad(self, component: dict[str, Any], vertex_features: torch.Tensor) -> torch.Tensor:
        x = component["x"].to(self.device).float()
        if x.shape[-1] >= 8:
            return x[:, 7]
        mean_grad = component.get("mean_abs_grad_rho", 1.0)
        if not torch.is_tensor(mean_grad):
            mean_grad = torch.tensor(float(mean_grad), dtype=vertex_features.dtype)
        return torch.full(
            (vertex_features.shape[0],),
            float(mean_grad.reshape(()).detach().cpu()) if torch.is_tensor(mean_grad) else float(mean_grad),
            device=self.device,
            dtype=vertex_features.dtype,
        )

    def _layer_tau(self, layer: dict[str, Any], dtype: torch.dtype) -> torch.Tensor:
        tau = layer["tau"]
        if not torch.is_tensor(tau):
            tau = torch.tensor(float(tau), dtype=dtype)
        return tau.reshape(()).to(device=self.device, dtype=dtype)

    def _encode_layer_component_attention(
        self,
        layer: dict[str, Any],
        delta_tau: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        component_tokens = []
        component_centers = []
        coarea_masses = []
        electron_masses = []
        tau = self._layer_tau(layer, dtype=torch.float32)
        for component in layer["components"]:
            encoded = self._encode_component(component)
            pooled = coarea_weighted_surface_pool(
                vertex_features=encoded["vertex_features"],
                verts=encoded["verts"],
                vertex_mass=encoded["vertex_mass"],
                abs_grad_rho=self._component_abs_grad(component, encoded["vertex_features"]),
            )
            coarea_mass = pooled["coarea_mass"]
            electron_mass = tau * delta_tau.to(device=self.device, dtype=coarea_mass.dtype) * coarea_mass
            token_input = torch.cat(
                [
                    pooled["embedding"],
                    pooled["center"],
                    coarea_mass.clamp_min(1e-8).log().reshape(1),
                    electron_mass.clamp_min(1e-8).log().reshape(1),
                    tau.to(dtype=pooled["embedding"].dtype).reshape(1),
                    delta_tau.to(device=self.device, dtype=pooled["embedding"].dtype).reshape(1),
                ],
                dim=0,
            )
            component_tokens.append(self.component_token_mlp(token_input))
            component_centers.append(pooled["center"])
            coarea_masses.append(coarea_mass)
            electron_masses.append(electron_mass)

        tokens = torch.stack(component_tokens, dim=0)
        coarea_mass_t = torch.stack(coarea_masses, dim=0)
        electron_mass_t = torch.stack(electron_masses, dim=0)
        h_layer, attn_weights = self.component_pool(tokens, component_mass=electron_mass_t)
        return h_layer, {
            "component_tokens": tokens,
            "component_centers": torch.stack(component_centers, dim=0),
            "coarea_masses": coarea_mass_t,
            "electron_masses": electron_mass_t,
            "layer_coarea_mass": coarea_mass_t.sum(),
            "layer_electron_mass": electron_mass_t.sum(),
            "attention_weights": attn_weights,
        }

    def _encode_layer_component_weighted(
        self,
        layer: dict[str, Any],
        delta_tau: torch.Tensor,
        weight_kind: str,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        component_embeddings = []
        component_centers = []
        coarea_masses = []
        electron_masses = []
        area_masses = []
        tau = self._layer_tau(layer, dtype=torch.float32)
        delta_tau = delta_tau.to(device=self.device, dtype=torch.float32)
        for component in layer["components"]:
            encoded = self._encode_component(component)
            vertex_mass = encoded["vertex_mass"]
            component_embedding = (encoded["vertex_features"] * vertex_mass.unsqueeze(-1)).sum(dim=0)
            component_embedding = component_embedding / vertex_mass.sum().clamp_min(1e-8)
            pooled = coarea_weighted_surface_pool(
                vertex_features=encoded["vertex_features"],
                verts=encoded["verts"],
                vertex_mass=vertex_mass,
                abs_grad_rho=self._component_abs_grad(component, encoded["vertex_features"]),
            )
            area_mass = vertex_mass.sum()
            coarea_mass = pooled["coarea_mass"]
            electron_mass = tau.to(dtype=coarea_mass.dtype).abs() * delta_tau.to(dtype=coarea_mass.dtype) * coarea_mass
            component_embeddings.append(component_embedding)
            component_centers.append(pooled["center"])
            area_masses.append(area_mass)
            coarea_masses.append(coarea_mass)
            electron_masses.append(electron_mass)

        emb_t = torch.stack(component_embeddings, dim=0)
        area_mass_t = torch.stack(area_masses, dim=0)
        coarea_mass_t = torch.stack(coarea_masses, dim=0)
        electron_mass_t = torch.stack(electron_masses, dim=0)
        mass_for_pool = area_mass_t if weight_kind == "area" else coarea_mass_t
        weights = _normalize_component_weights(mass_for_pool)
        h_layer = (weights.unsqueeze(-1) * emb_t).sum(dim=0)
        return h_layer, {
            "component_tokens": emb_t,
            "component_centers": torch.stack(component_centers, dim=0),
            "coarea_masses": coarea_mass_t,
            "electron_masses": electron_mass_t,
            "area_masses": area_mass_t,
            "layer_coarea_mass": coarea_mass_t.sum(),
            "layer_electron_mass": electron_mass_t.sum(),
            "layer_area_mass": area_mass_t.sum(),
            "attention_weights": weights,
        }

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        layers = batch["layers"]
        if len(layers) == 0:
            raise ValueError("batch must contain at least one layer.")
        delta_taus = _layer_delta_taus_from_layers(layers, device=self.device, dtype=torch.float32)

        layer_embeddings = []
        component_debug = []
        for layer_idx, layer in enumerate(layers):
            if self.pooling_type == "component_attention":
                h_layer, layer_debug = self._encode_layer_component_attention(layer, delta_taus[layer_idx])
            elif self.pooling_type == "component_coarea_weighted":
                h_layer, layer_debug = self._encode_layer_component_weighted(layer, delta_taus[layer_idx], "coarea")
            else:
                h_layer, layer_debug = self._encode_layer_component_weighted(layer, delta_taus[layer_idx], "area")
            component_debug.append(layer_debug)
            layer_embeddings.append(h_layer)
        h_layers = torch.stack(layer_embeddings, dim=0)
        if self.use_projected_layer_latent:
            s_layers = h_layers + self.layer_projector(h_layers)
        else:
            s_layers = h_layers

        z = build_interlayer_features(layers, device=self.device).to(dtype=h_layers.dtype)
        controls = self.control_encoder(z)
        if s_layers.shape[0] > 1:
            dynamics_pred = self.dynamics(s_layers[:-1], controls)
            dynamics_target = s_layers[1:] - s_layers[:-1]
        else:
            dynamics_pred = h_layers.new_empty((0, self.hidden_dim))
            dynamics_target = h_layers.new_empty((0, self.hidden_dim))

        layer_electron_masses = torch.stack([item["layer_electron_mass"] for item in component_debug], dim=0)
        layer_coarea_masses = torch.stack([item["layer_coarea_mass"] for item in component_debug], dim=0)
        state_masses_override = layer_electron_masses if self.use_component_layer_masses else None
        agg = self.aggregator(s_layers, controls, layers, state_masses_override=state_masses_override)
        debug: dict[str, Any] = {
            "num_components_per_layer": [len(layer["components"]) for layer in layers],
            "layer_embeddings": s_layers,
            "h_layers_raw": h_layers,
            "s_layers": s_layers,
            "layer_electron_masses": layer_electron_masses,
            "layer_coarea_masses": layer_coarea_masses,
            "component_centers": [item["component_centers"] for item in component_debug],
            "component_masses": [item["electron_masses"] for item in component_debug],
            "component_coarea_masses": [item["coarea_masses"] for item in component_debug],
            "component_attention_weights": [item["attention_weights"] for item in component_debug],
            "component_tokens": [item["component_tokens"] for item in component_debug],
        }
        pred = self.head(agg["embedding"].unsqueeze(0)).squeeze(-1)
        return {
            "pred": pred,
            "embedding": agg["embedding"].unsqueeze(0),
            "h_layers": h_layers,
            "s_layers": s_layers,
            "controls": controls,
            "z": z,
            "dynamics_pred": dynamics_pred,
            "dynamics_target": dynamics_target,
            "state_weights": agg["state_weights"],
            "control_weights": agg["control_weights"],
            "state_masses": agg["state_masses"],
            "control_masses": agg["control_masses"],
            "debug": debug,
        }
