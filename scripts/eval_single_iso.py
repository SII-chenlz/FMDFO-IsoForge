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
from src.train.engine import evaluate
from src.utils.io import read_json, read_yaml, write_json


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate single-isosurface PoissonNet regressor.")
    p.add_argument("--processed-dir", default="data/processed_single_iso")
    p.add_argument("--model-config", default="configs/model_single_iso_poisson.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    p.add_argument("--mesh-ops-backend", default="auto")
    args = p.parse_args()

    device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    model_cfg = read_yaml(args.model_config)
    stats = read_json(Path(args.processed_dir) / "target_stats.json")
    ds = SingleIsoMeshDataset(args.processed_dir, split=args.split)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=single_mesh_collate)
    model = SingleIsoPoissonRegressor(
        input_dim=int(model_cfg.get("input_dim", 7)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_blocks=int(model_cfg.get("num_blocks", 4)),
        readout_hidden_dim=int(model_cfg.get("readout_hidden_dim", 128)),
        mesh_ops_backend=args.mesh_ops_backend,
        config=model_cfg,
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    metrics = evaluate(
        model,
        loader,
        device,
        target_mean=float(stats["mean"]),
        target_std=float(stats["std"]),
    )
    print(metrics)
    if args.out:
        write_json(metrics, args.out)


if __name__ == "__main__":
    main()
