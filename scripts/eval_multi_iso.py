#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_multi_iso import build_model
from scripts.train_multi_iso import load_train_sections
from src.data.multi_iso_dataset import MultiIsoDataset, multi_iso_collate
from src.train.engine_multi_iso import evaluate_multi_iso
from src.utils.io import read_json, read_yaml, write_json


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate multi_iso_dynamics.")
    p.add_argument("--config", default="configs/multi_iso_dynamics.yaml")
    p.add_argument("--processed-dir")
    p.add_argument("--checkpoint")
    p.add_argument("--split")
    p.add_argument("--device")
    p.add_argument("--out", default=None)
    p.add_argument("--mesh-ops-backend")
    p.add_argument("--lambda-dyn", type=float)
    args = p.parse_args()
    data_cfg, model_cfg_from_file, train_cfg, runtime_cfg = load_train_sections(args.config)
    cfg = read_yaml(args.config)
    eval_cfg = dict(cfg.get("eval", {})) if isinstance(cfg.get("eval", {}), dict) else {}

    processed_dir = Path(args.processed_dir or data_cfg.get("processed_dir"))
    checkpoint = args.checkpoint or eval_cfg.get("checkpoint")
    split = args.split or eval_cfg.get("split", "test")
    out_path = args.out if args.out is not None else eval_cfg.get("out")
    lambda_dyn = float(args.lambda_dyn if args.lambda_dyn is not None else eval_cfg.get("lambda_dyn", train_cfg.get("lambda_dyn", 0.1)))
    mesh_ops_backend = args.mesh_ops_backend or str(runtime_cfg.get("mesh_ops_backend", "auto"))
    if checkpoint is None:
        raise ValueError("checkpoint must be provided either by --checkpoint or eval.checkpoint in the config.")

    device_name = args.device or eval_cfg.get("device", train_cfg.get("device", "cuda"))
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    ckpt = torch.load(checkpoint, map_location=device)
    model_cfg = ckpt.get("model_config") or model_cfg_from_file
    stats = ckpt.get("target_stats") or read_json(processed_dir / "target_stats.json")
    dataset = MultiIsoDataset(processed_dir, split=split)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=multi_iso_collate)

    model = build_model(model_cfg, mesh_ops_backend=mesh_ops_backend).to(device)
    model.load_state_dict(ckpt["model"])
    metrics = evaluate_multi_iso(
        model,
        loader,
        device,
        target_mean=float(stats["mean"]),
        target_std=float(stats["std"]),
        lambda_dyn=lambda_dyn,
    )
    print(metrics)
    if out_path:
        write_json(metrics, out_path)


if __name__ == "__main__":
    main()
