#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.isosurface import build_vertex_features, extract_single_isosurface
from src.data.manifest import load_splits, load_targets, save_manifest, save_split_and_stats
from src.utils.io import read_yaml, write_json
from src.utils.logging import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess EDBench into single-isosurface mesh cache.")
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--pkl-path")
    p.add_argument("--csv-path")
    p.add_argument("--processed-dir")
    p.add_argument("--split-col")
    p.add_argument("--target-index", type=int)
    p.add_argument("--target-name")
    p.add_argument("--tau", type=float)
    p.add_argument("--smooth-sigma", type=float)
    p.add_argument("--min-component-vertices", type=int)
    p.add_argument("--max-samples", type=int)
    return p.parse_args()


def cfg_get(args: argparse.Namespace, cfg: dict, key: str):
    value = getattr(args, key.replace("-", "_"), None)
    return cfg.get(key) if value is None else value


def main() -> None:
    args = parse_args()
    cfg = read_yaml(args.config)
    logger = get_logger()

    pkl_path = Path(cfg_get(args, cfg, "pkl_path"))
    csv_path = Path(cfg_get(args, cfg, "csv_path"))
    processed_dir = Path(cfg_get(args, cfg, "processed_dir"))
    split_col = cfg_get(args, cfg, "split_col")
    target_index = int(cfg_get(args, cfg, "target_index"))
    target_name = cfg_get(args, cfg, "target_name")
    tau = float(cfg_get(args, cfg, "tau"))
    smooth_sigma = float(cfg_get(args, cfg, "smooth_sigma"))
    min_component_vertices = int(cfg_get(args, cfg, "min_component_vertices"))
    max_samples = cfg_get(args, cfg, "max_samples")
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
        "multi_component": 0,
        "kept_largest_component": 0,
    }
    failures: list[dict[str, str]] = []

    for mol_id in tqdm(mol_ids, desc="single-iso", unit="mol"):
        out_path = mesh_dir / f"{mol_id}.npz"
        try:
            entry = raw[raw_key_by_id[mol_id]]
            mol = entry["mol"]
            ed = entry["electronic_density"]
            atom_coords = mol["coords"].astype(np.float32)
            atom_types = mol["x"].astype(np.int64)
            surface = extract_single_isosurface(
                ed["coords"],
                ed["density"],
                tau=tau,
                smooth_sigma=smooth_sigma,
                min_component_vertices=min_component_vertices,
            )
            x = build_vertex_features(surface)
            np.savez_compressed(
                out_path,
                verts=surface.verts,
                faces=surface.faces,
                normals=surface.normals,
                x=x,
                atom_coords=atom_coords,
                atom_types=atom_types,
                target=np.asarray(targets[mol_id], dtype=np.float32),
                tau=np.asarray(tau, dtype=np.float32),
            )
            counts["ok"] += 1
            if surface.num_components > 1:
                counts["multi_component"] += 1
            if surface.kept_largest_component:
                counts["kept_largest_component"] += 1
            rows.append(
                {
                    "mol_id": mol_id,
                    "split": split_by_id[mol_id],
                    "mesh_path": str(out_path.relative_to(processed_dir)),
                    "target": float(targets[mol_id]),
                    "tau": tau,
                    "num_vertices": int(len(surface.verts)),
                    "num_faces": int(len(surface.faces)),
                    "num_atoms": int(len(atom_types)),
                    "num_components": int(surface.num_components),
                    "kept_largest_component": bool(surface.kept_largest_component),
                }
            )
        except Exception as exc:
            counts["failed"] += 1
            failures.append({"mol_id": mol_id, "error": f"{type(exc).__name__}: {exc}"})

    save_manifest(rows, processed_dir)
    stats = save_split_and_stats(rows, splits, processed_dir, target_index=target_index, target_name=target_name)
    counts["multi_component_fraction"] = counts["multi_component"] / max(counts["ok"], 1)
    counts["target_mean"] = stats["mean"]
    counts["target_std"] = stats["std"]
    write_json({"counts": counts, "failures": failures[:200]}, processed_dir / "preprocess_stats.json")
    logger.info(f"Saved {len(rows)} meshes to {processed_dir}")
    logger.info(f"Multi-component fraction: {counts['multi_component_fraction']:.4f}")


if __name__ == "__main__":
    main()
