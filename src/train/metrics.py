from __future__ import annotations

import torch


def regression_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = pred.detach().float().view(-1)
    target = target.detach().float().view(-1)
    err = pred - target
    mae = err.abs().mean()
    rmse = torch.sqrt(err.pow(2).mean())
    ss_res = err.pow(2).sum()
    ss_tot = (target - target.mean()).pow(2).sum().clamp_min(1e-12)
    r2 = 1.0 - ss_res / ss_tot
    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2)}
