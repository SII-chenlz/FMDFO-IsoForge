from __future__ import annotations

import torch
import torch.nn as nn


def _layer_values(layers: list[dict], key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    values = []
    for layer in layers:
        value = layer[key]
        if not torch.is_tensor(value):
            value = torch.tensor(float(value), dtype=dtype)
        values.append(value.reshape(()).to(device=device, dtype=dtype))
    return torch.stack(values, dim=0)


def _layer_delta_taus(taus: torch.Tensor) -> torch.Tensor:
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
    masses = areas * _layer_delta_taus(taus) / grads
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

    def forward(self, h_layers: torch.Tensor, controls: torch.Tensor, layers: list[dict]) -> dict[str, torch.Tensor]:
        state_weights, state_masses = compute_state_weights(
            layers,
            weight_mode=self.weight_mode,
            device=h_layers.device,
            dtype=h_layers.dtype,
        )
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
