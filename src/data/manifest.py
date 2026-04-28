from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import read_jsonl, write_json, write_jsonl


TARGET_NAMES = (
    "DF-RKS Final",
    "Nuclear Repulsion",
    "One-Electron",
    "Two-Electron",
    "DFT XC",
    "Total",
)


def parse_label(label_str: str) -> np.ndarray:
    values = [float(v) for v in label_str.strip().split()]
    if len(values) != len(TARGET_NAMES):
        raise ValueError(f"Expected {len(TARGET_NAMES)} labels, got {len(values)}.")
    return np.asarray(values, dtype=np.float32)


def load_targets(csv_path: str | Path, target_index: int = 5) -> dict[str, float]:
    targets: dict[str, float] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mol_id = str(row["index"])
                targets[mol_id] = float(parse_label(row["label"])[target_index])
            except (KeyError, ValueError, IndexError):
                continue
    return targets


def load_splits(csv_path: str | Path, split_col: str = "scaffold_split") -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tag = row.get(split_col, "").strip()
            if tag == "valid":
                tag = "val"
            if tag in splits:
                splits[tag].append(str(row["index"]))
    return splits


def compute_target_stats(rows: list[dict[str, Any]], train_ids: list[str]) -> dict[str, float]:
    train_set = set(train_ids)
    values = [float(row["target"]) for row in rows if row["mol_id"] in train_set]
    if not values:
        raise ValueError("No train targets found while computing target stats.")
    arr = np.asarray(values, dtype=np.float32)
    std = float(arr.std())
    return {"mean": float(arr.mean()), "std": std if std >= 1e-8 else 1.0}


def save_manifest(rows: list[dict[str, Any]], processed_dir: str | Path) -> None:
    processed_dir = Path(processed_dir)
    write_jsonl(rows, processed_dir / "manifest.jsonl")


def load_manifest(processed_dir: str | Path, split: str | None = None) -> list[dict[str, Any]]:
    rows = read_jsonl(Path(processed_dir) / "manifest.jsonl")
    if split is None:
        return rows
    return [row for row in rows if row.get("split") == split]


def save_split_and_stats(
    rows: list[dict[str, Any]],
    splits: dict[str, list[str]],
    processed_dir: str | Path,
    target_index: int,
    target_name: str | None = None,
) -> dict[str, float]:
    processed_dir = Path(processed_dir)
    present_ids = {row["mol_id"] for row in rows}
    filtered_splits = {
        key: [mol_id for mol_id in ids if mol_id in present_ids]
        for key, ids in splits.items()
    }
    stats = compute_target_stats(rows, filtered_splits["train"])
    payload = {
        "target_index": int(target_index),
        "target_name": target_name or TARGET_NAMES[target_index],
        "mean": stats["mean"],
        "std": stats["std"],
    }
    write_json(filtered_splits, processed_dir / "split.json")
    write_json(payload, processed_dir / "target_stats.json")
    return stats
