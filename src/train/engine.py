from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.train.losses import regression_loss
from src.train.metrics import regression_metrics


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    target_mean: float,
    target_std: float,
    loss_name: str = "huber",
    huber_delta: float = 1.0,
    grad_clip: float | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    preds_raw = []
    targets_raw = []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
        target = batch["target_norm"]
        loss = regression_loss(out["pred"], target, name=loss_name, huber_delta=huber_delta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += float(loss.detach())
        preds_raw.append((out["pred"].detach().cpu() * target_std) + target_mean)
        targets_raw.append(batch["target"].detach().cpu())
    metrics = regression_metrics(torch.cat(preds_raw), torch.cat(targets_raw))
    metrics["loss"] = total_loss / max(len(loader), 1)
    return metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
    loss_name: str = "huber",
    huber_delta: float = 1.0,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    preds_raw = []
    targets_raw = []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
        target = batch["target_norm"]
        loss = regression_loss(out["pred"], target, name=loss_name, huber_delta=huber_delta)
        total_loss += float(loss.detach())
        preds_raw.append((out["pred"].detach().cpu() * target_std) + target_mean)
        targets_raw.append(batch["target"].detach().cpu())
    metrics = regression_metrics(torch.cat(preds_raw), torch.cat(targets_raw))
    metrics["loss"] = total_loss / max(len(loader), 1)
    return metrics


def prefix_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}
