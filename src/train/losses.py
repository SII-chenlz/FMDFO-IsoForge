from __future__ import annotations

import torch
import torch.nn.functional as F


def regression_loss(pred: torch.Tensor, target: torch.Tensor, name: str = "huber", huber_delta: float = 1.0) -> torch.Tensor:
    if name == "mse":
        return F.mse_loss(pred, target)
    if name == "mae":
        return F.l1_loss(pred, target)
    if name == "huber":
        return F.huber_loss(pred, target, delta=huber_delta)
    raise ValueError(f"Unknown loss: {name}")


def dynamics_consistency_loss(pred_delta: torch.Tensor, target_delta: torch.Tensor) -> torch.Tensor:
    if pred_delta.shape != target_delta.shape:
        raise ValueError(f"pred_delta and target_delta shapes must match, got {pred_delta.shape} and {target_delta.shape}.")
    if pred_delta.numel() == 0:
        return pred_delta.sum() * 0.0
    return F.mse_loss(pred_delta, target_delta)
