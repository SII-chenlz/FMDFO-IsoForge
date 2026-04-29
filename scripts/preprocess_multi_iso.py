#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.manifest import load_splits, load_targets, save_manifest, save_split_and_stats
from src.data.multi_isosurface import extract_multi_isosurfaces, multi_iso_manifest_row, save_multi_iso_npz
from src.utils.io import read_yaml, write_json
from src.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess EDBench into multi-isosurface mesh cache.")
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
    p.add_argument("--max-samples", type=int)
    return p.parse_args()


def cfg_get(args: argparse.Namespace, cfg: dict, key: str):
    value = getattr(args, key.replace("-", "_"), None)
    return cfg.get(key) if value is None else value


def load_preprocess_sections(config_path: str) -> tuple[dict, dict]:
    cfg = read_yaml(config_path)
    if "data" in cfg or "preprocess" in cfg:
        data_cfg = dict(cfg.get("data", {}))
        preprocess_cfg = dict(cfg.get("preprocess", {}))
    else:
        data_cfg = dict(cfg)
        preprocess_cfg = dict(cfg)
    return data_cfg, preprocess_cfg


def main() -> None:
    args = parse_args()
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
    max_samples = args.max_samples if args.max_samples is not None else data_cfg.get("max_samples")
    if max_samples is not None:
        max_samples = int(max_samples)

    mesh_dir = processed_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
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
            save_multi_iso_npz(
                out_path,
                sample,
                atom_coords=atom_coords,
                atom_types=atom_types,
                target=float(targets[mol_id]),
            )
            row = multi_iso_manifest_row(
                mol_id=mol_id,
                split=split_by_id[mol_id],
                mesh_path=str(out_path.relative_to(processed_dir)),
                target=float(targets[mol_id]),
                sample=sample,
                num_atoms=len(atom_types),
            )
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

    save_manifest(rows, processed_dir)
    stats = save_split_and_stats(rows, splits, processed_dir, target_index=target_index, target_name=target_name)
    counts["target_mean"] = stats["mean"]
    counts["target_std"] = stats["std"]
    counts["avg_components_per_layer"] = counts["total_components"] / max(counts["total_layers"], 1)
    write_json({"counts": counts, "failures": failures[:200]}, processed_dir / "preprocess_stats.json")
    logger.info(f"Saved {len(rows)} multi-isosurface samples to {processed_dir}")
    logger.info(f"Average components per layer: {counts['avg_components_per_layer']:.4f}")


if __name__ == "__main__":
    main()
