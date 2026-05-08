#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.manifest import load_splits, load_targets, save_manifest, save_split_and_stats
from src.data.multi_iso_dataset import MultiIsoDataset, multi_iso_collate
from src.data.multi_isosurface import extract_multi_isosurfaces, multi_iso_manifest_row, multi_iso_npz_bytes, save_multi_iso_npz
from src.data.packed_cache import PackedSampleWriter
from src.models.multi_iso_dynamics import MultiIsoDynamicsRegressor
from src.training import evaluate_multi_iso, prefix_metrics, train_one_epoch_multi_iso
from src.utils.io import read_json, read_yaml, write_json
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def load_preprocess_sections(config_path: str) -> tuple[dict, dict]:
    cfg = read_yaml(config_path)
    if "data" in cfg or "preprocess" in cfg:
        return dict(cfg.get("data", {})), dict(cfg.get("preprocess", {}))
    return dict(cfg), dict(cfg)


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


def _override(cfg: dict, args: argparse.Namespace, key: str):
    value = getattr(args, key.replace("-", "_"), None)
    return cfg.get(key) if value is None else value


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


def scheduled_lambda_dyn(epoch: int, lambda_dyn: float, warmup_epochs: int = 0, ramp_epochs: int = 0) -> float:
    if epoch <= max(int(warmup_epochs), 0):
        return 0.0
    if ramp_epochs <= 0:
        return float(lambda_dyn)
    progress = min(1.0, (epoch - int(warmup_epochs)) / max(int(ramp_epochs), 1))
    return float(lambda_dyn) * progress


def run_preprocess(args: argparse.Namespace) -> None:
    data_cfg, preprocess_cfg = load_preprocess_sections(args.config)
    logger = get_logger()

    pkl_path = Path(args.pkl_path or data_cfg.get("pkl_path"))
    csv_path = Path(args.csv_path or data_cfg.get("csv_path"))
    processed_dir = Path(args.processed_dir or data_cfg.get("processed_dir"))
    split_col = args.split_col or data_cfg.get("split_col")
    target_index = int(args.target_index if args.target_index is not None else data_cfg.get("target_index"))
    target_name = args.target_name or data_cfg.get("target_name")
    tau_strategy = args.tau_strategy or preprocess_cfg.get("tau_strategy")
    num_levels = int(args.num_levels if args.num_levels is not None else preprocess_cfg.get("num_levels"))
    quantiles = args.quantiles if args.quantiles is not None else preprocess_cfg.get("quantiles")
    smooth_sigma = float(args.smooth_sigma if args.smooth_sigma is not None else preprocess_cfg.get("smooth_sigma"))
    min_component_vertices = int(
        args.min_component_vertices
        if args.min_component_vertices is not None
        else preprocess_cfg.get("min_component_vertices")
    )
    feature_version = str(args.feature_version or preprocess_cfg.get("feature_version"))
    cache_mesh_ops = bool(args.cache_mesh_ops or preprocess_cfg.get("cache_mesh_ops", False))
    mesh_ops_backend = args.mesh_ops_backend or str(preprocess_cfg.get("mesh_ops_backend", "auto"))
    cache_format = str(args.cache_format or preprocess_cfg.get("cache_format", "sqlite"))
    if cache_format not in {"sqlite", "npz"}:
        raise ValueError(f"Unsupported cache_format={cache_format!r}; expected 'sqlite' or 'npz'.")
    max_samples = args.max_samples if args.max_samples is not None else data_cfg.get("max_samples")
    if max_samples is not None:
        max_samples = int(max_samples)

    processed_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir = processed_dir / "meshes"
    if cache_format == "npz":
        mesh_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = processed_dir / "samples.sqlite"
    if cache_format == "sqlite":
        for stale_path in (sqlite_path, sqlite_path.with_name(sqlite_path.name + "-journal")):
            if stale_path.exists():
                stale_path.unlink()
    logger.info(f"Loading EDBench PKL: {pkl_path}")
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    targets = load_targets(csv_path, target_index=target_index)
    splits = load_splits(csv_path, split_col=split_col)
    split_by_id = {mol_id: split for split, ids in splits.items() for mol_id in ids}

    raw_key_by_id = {str(mol_id): mol_id for mol_id in raw.keys()}
    mol_ids = [mol_id for mol_id in raw_key_by_id if mol_id in targets and mol_id in split_by_id]
    if max_samples is not None:
        mol_ids = mol_ids[:max_samples]

    rows = []
    counts = {
        "total": len(mol_ids),
        "ok": 0,
        "failed": 0,
        "total_layers": 0,
        "total_components": 0,
        "multi_component_layers": 0,
    }
    failures: list[dict[str, str]] = []

    writer_ctx = PackedSampleWriter(sqlite_path) if cache_format == "sqlite" else None
    try:
        for mol_id in tqdm(mol_ids, desc="multi-iso", unit="mol"):
            out_path = mesh_dir / f"{mol_id}.npz"
            try:
                entry = raw[raw_key_by_id[mol_id]]
                mol = entry["mol"]
                ed = entry["electronic_density"]
                atom_coords = mol["coords"]
                atom_types = mol["x"]
                sample = extract_multi_isosurfaces(
                    ed["coords"],
                    ed["density"],
                    tau_strategy=tau_strategy,
                    num_levels=num_levels,
                    quantiles=quantiles,
                    smooth_sigma=smooth_sigma,
                    min_component_vertices=min_component_vertices,
                    feature_version=feature_version,
                )
                if cache_format == "sqlite":
                    assert writer_ctx is not None
                    writer_ctx.write(
                        mol_id,
                        multi_iso_npz_bytes(
                            sample,
                            atom_coords=atom_coords,
                            atom_types=atom_types,
                            target=float(targets[mol_id]),
                            cache_mesh_ops=cache_mesh_ops,
                            mesh_ops_backend=mesh_ops_backend,
                        ),
                    )
                    row = multi_iso_manifest_row(
                        mol_id=mol_id,
                        split=split_by_id[mol_id],
                        mesh_path="",
                        target=float(targets[mol_id]),
                        sample=sample,
                        num_atoms=len(atom_types),
                    )
                    row["storage"] = "sqlite"
                    row["cache_path"] = sqlite_path.name
                else:
                    save_multi_iso_npz(
                        out_path,
                        sample,
                        atom_coords=atom_coords,
                        atom_types=atom_types,
                        target=float(targets[mol_id]),
                        cache_mesh_ops=cache_mesh_ops,
                        mesh_ops_backend=mesh_ops_backend,
                    )
                    row = multi_iso_manifest_row(
                        mol_id=mol_id,
                        split=split_by_id[mol_id],
                        mesh_path=str(out_path.relative_to(processed_dir)),
                        target=float(targets[mol_id]),
                        sample=sample,
                        num_atoms=len(atom_types),
                    )
                    row["storage"] = "npz"
                rows.append(row)
                counts["ok"] += 1
                counts["total_layers"] += len(sample.layers)
                for layer in sample.layers:
                    counts["total_components"] += len(layer.components)
                    if len(layer.components) > 1:
                        counts["multi_component_layers"] += 1
            except Exception as exc:
                counts["failed"] += 1
                failures.append({"mol_id": mol_id, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if writer_ctx is not None:
            writer_ctx.close()

    save_manifest(rows, processed_dir)
    stats = save_split_and_stats(rows, splits, processed_dir, target_index=target_index, target_name=target_name)
    counts["target_mean"] = stats["mean"]
    counts["target_std"] = stats["std"]
    counts["avg_components_per_layer"] = counts["total_components"] / max(counts["total_layers"], 1)
    write_json({"counts": counts, "failures": failures[:200]}, processed_dir / "preprocess_stats.json")
    logger.info(f"Saved {len(rows)} multi-isosurface samples to {processed_dir}")
    logger.info(f"Average components per layer: {counts['avg_components_per_layer']:.4f}")


def run_train(args: argparse.Namespace) -> None:
    data_cfg, model_cfg, train_cfg, runtime_cfg = load_train_sections(args.config)
    logger = get_logger()

    processed_dir = Path(args.processed_dir or data_cfg.get("processed_dir") or train_cfg.get("processed_dir"))
    run_dir = Path(_override(train_cfg, args, "run_dir"))
    device_name = _override(train_cfg, args, "device")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    epochs = int(_override(train_cfg, args, "epochs"))
    lr = float(_override(train_cfg, args, "lr"))
    lambda_dyn = float(_override(train_cfg, args, "lambda_dyn"))
    lambda_dyn_warmup_epochs = int(train_cfg.get("lambda_dyn_warmup_epochs", 0))
    lambda_dyn_ramp_epochs = int(train_cfg.get("lambda_dyn_ramp_epochs", 0))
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
        lambda_dyn_eff = scheduled_lambda_dyn(
            epoch,
            lambda_dyn=lambda_dyn,
            warmup_epochs=lambda_dyn_warmup_epochs,
            ramp_epochs=lambda_dyn_ramp_epochs,
        )
        train_metrics = train_one_epoch_multi_iso(
            model,
            train_loader,
            optimizer,
            device,
            target_mean=target_mean,
            target_std=target_std,
            loss_name=str(train_cfg.get("loss", "huber")),
            huber_delta=float(train_cfg.get("huber_delta", 1.0)),
            lambda_dyn=lambda_dyn_eff,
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
            lambda_dyn=lambda_dyn_eff,
        )
        if scheduler is not None:
            scheduler.step(val_metrics["mae"])

        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "lr": lr_now,
            "lambda_dyn": lambda_dyn_eff,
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
            f"lambda_dyn={lambda_dyn_eff:.3e} "
            f"train_mae={train_metrics['mae']:.6f} val_mae={val_metrics['mae']:.6f} "
            f"val_rmse={val_metrics['rmse']:.6f} val_loss={val_metrics['loss']:.6f}"
        )


def run_eval(args: argparse.Namespace) -> None:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FM-DFO multi_iso_dynamics command runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preprocess", help="Build multi-isosurface cache.")
    p.add_argument("--config", default="configs/multi_iso_dynamics.yaml")
    p.add_argument("--pkl-path")
    p.add_argument("--csv-path")
    p.add_argument("--processed-dir")
    p.add_argument("--split-col")
    p.add_argument("--target-index", type=int)
    p.add_argument("--target-name")
    p.add_argument("--tau-strategy")
    p.add_argument("--num-levels", type=int)
    p.add_argument("--quantiles", type=float, nargs="+")
    p.add_argument("--smooth-sigma", type=float)
    p.add_argument("--min-component-vertices", type=int)
    p.add_argument("--feature-version")
    p.add_argument("--cache-mesh-ops", action="store_true")
    p.add_argument("--mesh-ops-backend")
    p.add_argument("--cache-format", choices=["sqlite", "npz"])
    p.add_argument("--max-samples", type=int)
    p.set_defaults(func=run_preprocess)

    p = sub.add_parser("train", help="Train multi_iso_dynamics.")
    p.add_argument("--config", default="configs/multi_iso_dynamics.yaml")
    p.add_argument("--processed-dir")
    p.add_argument("--run-dir")
    p.add_argument("--device")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--lambda-dyn", type=float)
    p.add_argument("--mesh-ops-backend")
    p.set_defaults(func=run_train)

    p = sub.add_parser("eval", help="Evaluate multi_iso_dynamics.")
    p.add_argument("--config", default="configs/multi_iso_dynamics.yaml")
    p.add_argument("--processed-dir")
    p.add_argument("--checkpoint")
    p.add_argument("--split")
    p.add_argument("--device")
    p.add_argument("--out", default=None)
    p.add_argument("--mesh-ops-backend")
    p.add_argument("--lambda-dyn", type=float)
    p.set_defaults(func=run_eval)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
