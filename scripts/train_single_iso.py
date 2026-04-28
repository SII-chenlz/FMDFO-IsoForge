#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.edbench_dataset import SingleIsoMeshDataset, single_mesh_collate
from src.models.single_iso_regressor import SingleIsoPoissonRegressor
from src.train.engine import evaluate, prefix_metrics, train_one_epoch
from src.utils.io import read_json, read_yaml, write_json
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train single-isosurface PoissonNet regressor.")
    p.add_argument("--train-config", default="configs/train.yaml")
    p.add_argument("--model-config", default="configs/model_single_iso_poisson.yaml")
    p.add_argument("--processed-dir")
    p.add_argument("--run-dir")
    p.add_argument("--device")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--mesh-ops-backend", default="auto")
    return p.parse_args()


def override(cfg: dict, args: argparse.Namespace, key: str):
    value = getattr(args, key.replace("-", "_"), None)
    return cfg.get(key) if value is None else value


def main() -> None:
    args = parse_args()
    train_cfg = read_yaml(args.train_config)
    model_cfg = read_yaml(args.model_config)
    logger = get_logger()

    processed_dir = Path(override(train_cfg, args, "processed_dir"))
    run_dir = Path(override(train_cfg, args, "run_dir"))
    device_name = override(train_cfg, args, "device")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    epochs = int(override(train_cfg, args, "epochs"))
    lr = float(override(train_cfg, args, "lr"))
    seed_everything(int(train_cfg.get("seed", 0)))
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SingleIsoMeshDataset(processed_dir, split="train")
    val_ds = SingleIsoMeshDataset(processed_dir, split="val")
    stats = read_json(processed_dir / "target_stats.json")
    target_mean = float(stats["mean"])
    target_std = float(stats["std"])

    batch_size = int(train_cfg.get("batch_size", 1))
    if batch_size != 1:
        raise ValueError("V1 only supports batch_size=1.")
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=single_mesh_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=single_mesh_collate,
    )

    model = SingleIsoPoissonRegressor(
        input_dim=int(model_cfg.get("input_dim", 7)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_blocks=int(model_cfg.get("num_blocks", 4)),
        readout_hidden_dim=int(model_cfg.get("readout_hidden_dim", 128)),
        mesh_ops_backend=args.mesh_ops_backend,
        config=model_cfg,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(train_cfg.get("weight_decay", 0.0)))

    best_val = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            target_mean=target_mean,
            target_std=target_std,
            loss_name=str(train_cfg.get("loss", "huber")),
            huber_delta=float(train_cfg.get("huber_delta", 1.0)),
            grad_clip=float(train_cfg.get("grad_clip", 0.0)),
        )
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            target_mean=target_mean,
            target_std=target_std,
            loss_name=str(train_cfg.get("loss", "huber")),
            huber_delta=float(train_cfg.get("huber_delta", 1.0)),
        )
        row = {"epoch": epoch, **prefix_metrics("train", train_metrics), **prefix_metrics("val", val_metrics)}
        history.append(row)
        write_json({"history": history}, run_dir / "metrics.json")
        torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": row}, run_dir / "last.pt")
        if val_metrics["mae"] < best_val:
            best_val = val_metrics["mae"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": row}, run_dir / "best.pt")
        logger.info(
            f"epoch={epoch:03d} train_mae={train_metrics['mae']:.6f} "
            f"val_mae={val_metrics['mae']:.6f} val_rmse={val_metrics['rmse']:.6f}"
        )


if __name__ == "__main__":
    main()
