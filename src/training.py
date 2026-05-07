from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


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


def _target_to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    target = batch["target"].to(device)
    target_norm = batch["target_norm"].to(device)
    return target, target_norm


def multi_iso_total_loss(
    out: dict[str, torch.Tensor],
    target_norm: torch.Tensor,
    loss_name: str = "huber",
    huber_delta: float = 1.0,
    lambda_dyn: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    reg = regression_loss(out["pred"], target_norm, name=loss_name, huber_delta=huber_delta)
    dyn = dynamics_consistency_loss(out["dynamics_pred"], out["dynamics_target"])
    total = reg + float(lambda_dyn) * dyn
    return total, {"loss_reg": reg.detach(), "loss_dyn": dyn.detach()}


def train_one_epoch_multi_iso(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    target_mean: float,
    target_std: float,
    loss_name: str = "huber",
    huber_delta: float = 1.0,
    lambda_dyn: float = 0.1,
    grad_clip: float | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_reg = 0.0
    total_dyn = 0.0
    preds_raw = []
    targets_raw = []

    for batch in loader:
        target, target_norm = _target_to_device(batch, device)
        out = model(batch)
        loss, parts = multi_iso_total_loss(
            out,
            target_norm,
            loss_name=loss_name,
            huber_delta=huber_delta,
            lambda_dyn=lambda_dyn,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += float(loss.detach())
        total_reg += float(parts["loss_reg"])
        total_dyn += float(parts["loss_dyn"])
        preds_raw.append((out["pred"].detach().cpu() * target_std) + target_mean)
        targets_raw.append(target.detach().cpu())

    metrics = regression_metrics(torch.cat(preds_raw), torch.cat(targets_raw))
    denom = max(len(loader), 1)
    metrics["loss"] = total_loss / denom
    metrics["loss_reg"] = total_reg / denom
    metrics["loss_dyn"] = total_dyn / denom
    return metrics


@torch.no_grad()
def evaluate_multi_iso(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
    loss_name: str = "huber",
    huber_delta: float = 1.0,
    lambda_dyn: float = 0.1,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_reg = 0.0
    total_dyn = 0.0
    preds_raw = []
    targets_raw = []

    for batch in loader:
        target, target_norm = _target_to_device(batch, device)
        out = model(batch)
        loss, parts = multi_iso_total_loss(
            out,
            target_norm,
            loss_name=loss_name,
            huber_delta=huber_delta,
            lambda_dyn=lambda_dyn,
        )
        total_loss += float(loss.detach())
        total_reg += float(parts["loss_reg"])
        total_dyn += float(parts["loss_dyn"])
        preds_raw.append((out["pred"].detach().cpu() * target_std) + target_mean)
        targets_raw.append(target.detach().cpu())

    metrics = regression_metrics(torch.cat(preds_raw), torch.cat(targets_raw))
    denom = max(len(loader), 1)
    metrics["loss"] = total_loss / denom
    metrics["loss_reg"] = total_reg / denom
    metrics["loss_dyn"] = total_dyn / denom
    return metrics


def prefix_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}
