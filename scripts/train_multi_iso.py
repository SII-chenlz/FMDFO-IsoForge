#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.multi_iso_dataset import MultiIsoDataset, multi_iso_collate
from src.models.multi_iso import MultiIsoDynamicsRegressor
from src.train.engine_multi_iso import evaluate_multi_iso, prefix_metrics, train_one_epoch_multi_iso
from src.utils.io import read_json, read_yaml, write_json
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train multi_iso_dynamics.")
    p.add_argument("--config", default="configs/multi_iso_dynamics.yaml")
    p.add_argument("--processed-dir")
    p.add_argument("--run-dir")
    p.add_argument("--device")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--lambda-dyn", type=float)
    p.add_argument("--mesh-ops-backend")
    return p.parse_args()


def override(cfg: dict, args: argparse.Namespace, key: str):
    value = getattr(args, key.replace("-", "_"), None)
    return cfg.get(key) if value is None else value


def load_train_sections(config_path: str) -> tuple[dict, dict, dict, dict]:
    cfg = read_yaml(config_path)
    if "model" in cfg or "train" in cfg or "data" in cfg:
        data_cfg = dict(cfg.get("data", {}))
        model_cfg = dict(cfg.get("model", {}))
        train_cfg = dict(cfg.get("train", {}))
        runtime_cfg = dict(cfg.get("runtime", {}))
    else:
        data_cfg = {}
        model_cfg = dict(cfg)
        train_cfg = dict(cfg)
        runtime_cfg = {}
    if "processed_dir" in cfg and "processed_dir" not in data_cfg:
        data_cfg["processed_dir"] = cfg["processed_dir"]
    return data_cfg, model_cfg, train_cfg, runtime_cfg


def build_model(model_cfg: dict, mesh_ops_backend: str) -> MultiIsoDynamicsRegressor:
    return MultiIsoDynamicsRegressor(
        input_dim=int(model_cfg.get("input_dim", 8)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_blocks=int(model_cfg.get("num_blocks", 4)),
        num_dynamics_bases=int(model_cfg.get("num_dynamics_bases", 8)),
        control_hidden_dim=int(model_cfg.get("control_hidden_dim", 64)),
        aggregation_dim=int(model_cfg.get("aggregation_dim", 128)),
        readout_hidden_dim=int(model_cfg.get("readout_hidden_dim", 128)),
        mesh_ops_backend=mesh_ops_backend,
        config=model_cfg,
    )


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg: dict):
    if str(train_cfg.get("lr_scheduler", "plateau")) != "plateau":
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=str(train_cfg.get("plateau_mode", "min")),
        factor=float(train_cfg.get("plateau_factor", 0.5)),
        patience=int(train_cfg.get("plateau_patience", 8)),
        min_lr=float(train_cfg.get("plateau_min_lr", 1e-6)),
    )


def main() -> None:
    args = parse_args()
    data_cfg, model_cfg, train_cfg, runtime_cfg = load_train_sections(args.config)
    logger = get_logger()

    processed_dir = Path(args.processed_dir or data_cfg.get("processed_dir") or train_cfg.get("processed_dir"))
    run_dir = Path(override(train_cfg, args, "run_dir"))
    device_name = override(train_cfg, args, "device")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    epochs = int(override(train_cfg, args, "epochs"))
    lr = float(override(train_cfg, args, "lr"))
    lambda_dyn = float(override(train_cfg, args, "lambda_dyn"))
    seed_everything(int(train_cfg.get("seed", 0)))
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = MultiIsoDataset(processed_dir, split="train")
    val_ds = MultiIsoDataset(processed_dir, split="val")
    stats = read_json(processed_dir / "target_stats.json")
    target_mean = float(stats["mean"])
    target_std = float(stats["std"])

    batch_size = int(train_cfg.get("batch_size", 1))
    if batch_size != 1:
        raise ValueError("multi_iso_dynamics currently supports batch_size=1.")
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=multi_iso_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=multi_iso_collate,
    )

    mesh_ops_backend = args.mesh_ops_backend or str(runtime_cfg.get("mesh_ops_backend", "auto"))
    model = build_model(model_cfg, mesh_ops_backend=mesh_ops_backend).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    scheduler = build_scheduler(optimizer, train_cfg)

    best_val_mae = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch_multi_iso(
            model,
            train_loader,
            optimizer,
            device,
            target_mean=target_mean,
            target_std=target_std,
            loss_name=str(train_cfg.get("loss", "huber")),
            huber_delta=float(train_cfg.get("huber_delta", 1.0)),
            lambda_dyn=lambda_dyn,
            grad_clip=float(train_cfg.get("grad_clip", 0.0)),
        )
        val_metrics = evaluate_multi_iso(
            model,
            val_loader,
            device,
            target_mean=target_mean,
            target_std=target_std,
            loss_name=str(train_cfg.get("loss", "huber")),
            huber_delta=float(train_cfg.get("huber_delta", 1.0)),
            lambda_dyn=lambda_dyn,
        )
        if scheduler is not None:
            scheduler.step(val_metrics["mae"])

        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "lr": lr_now,
            **prefix_metrics("train", train_metrics),
            **prefix_metrics("val", val_metrics),
        }
        history.append(row)
        write_json({"history": history, "best_val_mae": best_val_mae}, run_dir / "metrics.json")

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "epoch": epoch,
            "metrics": row,
            "model_config": model_cfg,
            "train_config": train_cfg,
            "data_config": data_cfg,
            "runtime_config": runtime_cfg,
            "target_stats": {"mean": target_mean, "std": target_std},
        }
        torch.save(checkpoint, run_dir / "last.pt")
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            checkpoint["best_val_mae"] = best_val_mae
            torch.save(checkpoint, run_dir / "best.pt")
            write_json({"history": history, "best_val_mae": best_val_mae}, run_dir / "metrics.json")

        logger.info(
            f"epoch={epoch:03d} lr={lr_now:.3e} "
            f"train_mae={train_metrics['mae']:.6f} val_mae={val_metrics['mae']:.6f} "
            f"val_rmse={val_metrics['rmse']:.6f} val_loss={val_metrics['loss']:.6f}"
        )


if __name__ == "__main__":
    main()
