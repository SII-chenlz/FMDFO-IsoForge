from __future__ import annotations

import torch
import torch.nn as nn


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
