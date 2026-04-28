from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.manifest import load_manifest
from src.utils.io import read_json


class SingleIsoMeshDataset(Dataset):
    def __init__(self, processed_dir: str | Path, split: str):
        self.processed_dir = Path(processed_dir)
        self.rows = load_manifest(self.processed_dir, split=split)
        if not self.rows:
            raise ValueError(f"No manifest rows found for split={split!r}.")
        stats = read_json(self.processed_dir / "target_stats.json")
        self.target_mean = float(stats["mean"])
        self.target_std = float(stats["std"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        mesh_path = self.processed_dir / row["mesh_path"]
        data = np.load(mesh_path)
        target = float(row["target"])
        target_norm = (target - self.target_mean) / self.target_std
        return {
            "mol_id": row["mol_id"],
            "x": torch.from_numpy(data["x"].astype(np.float32)),
            "verts": torch.from_numpy(data["verts"].astype(np.float32)),
            "faces": torch.from_numpy(data["faces"].astype(np.int64)),
            "normals": torch.from_numpy(data["normals"].astype(np.float32)),
            "atom_coords": torch.from_numpy(data["atom_coords"].astype(np.float32)),
            "atom_types": torch.from_numpy(data["atom_types"].astype(np.int64)),
            "target": torch.tensor(target, dtype=torch.float32),
            "target_norm": torch.tensor(target_norm, dtype=torch.float32),
        }


def single_mesh_collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if len(samples) != 1:
        raise ValueError("V1 collate only supports batch_size=1 for variable-size meshes.")
    sample = samples[0]
    return {
        "mol_id": [sample["mol_id"]],
        "x": sample["x"].unsqueeze(0),
        "verts": sample["verts"].unsqueeze(0),
        "faces": sample["faces"].unsqueeze(0),
        "normals": sample["normals"].unsqueeze(0),
        "atom_coords": sample["atom_coords"].unsqueeze(0),
        "atom_types": sample["atom_types"].unsqueeze(0),
        "target": sample["target"].view(1),
        "target_norm": sample["target_norm"].view(1),
    }
