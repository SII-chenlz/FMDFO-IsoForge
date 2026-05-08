from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.manifest import load_manifest
from src.data.packed_cache import PackedSampleReader
from src.utils.io import read_json


def _scalar_tensor(value: np.ndarray | float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(float(np.asarray(value)), dtype=dtype)


def _component_mesh_ops(data: np.lib.npyio.NpzFile, comp_prefix: str) -> dict[str, torch.Tensor | str] | None:
    if f"{comp_prefix}_G" not in data:
        raise ValueError(
            f"Cached mesh operators are missing for {comp_prefix}. "
            "Re-run preprocessing with --cache-mesh-ops."
        )
    out: dict[str, torch.Tensor | str] = {
        "backend": str(np.asarray(data[f"{comp_prefix}_ops_backend"])) if f"{comp_prefix}_ops_backend" in data else "cached",
        "vertex_mass": torch.from_numpy(data[f"{comp_prefix}_vertex_mass"].astype(np.float32)),
        "G": torch.from_numpy(data[f"{comp_prefix}_G"].astype(np.float32)),
        "M": torch.from_numpy(data[f"{comp_prefix}_M"].astype(np.float32)),
    }
    if f"{comp_prefix}_lap_indices" in data:
        out["lap_indices"] = torch.from_numpy(data[f"{comp_prefix}_lap_indices"].astype(np.int64))
        out["lap_values"] = torch.from_numpy(data[f"{comp_prefix}_lap_values"].astype(np.float32))
    if f"{comp_prefix}_stiffness" in data:
        out["stiffness"] = torch.from_numpy(data[f"{comp_prefix}_stiffness"].astype(np.float32))
    return out


class MultiIsoDataset(Dataset):
    def __init__(self, processed_dir: str | Path, split: str):
        self.processed_dir = Path(processed_dir)
        self.rows = load_manifest(self.processed_dir, split=split)
        if not self.rows:
            raise ValueError(f"No manifest rows found for split={split!r}.")
        stats = read_json(self.processed_dir / "target_stats.json")
        self.target_mean = float(stats["mean"])
        self.target_std = float(stats["std"])
        self._packed_reader: PackedSampleReader | None = None

    def _load_npz(self, row: dict[str, Any]) -> np.lib.npyio.NpzFile:
        storage = row.get("storage", "npz")
        if storage == "sqlite":
            if self._packed_reader is None:
                cache_path = row.get("cache_path", "samples.sqlite")
                self._packed_reader = PackedSampleReader(self.processed_dir / cache_path)
            return np.load(io.BytesIO(self._packed_reader.read(row["mol_id"])))
        if storage == "npz":
            return np.load(self.processed_dir / row["mesh_path"])
        raise ValueError(f"Unsupported sample storage={storage!r}.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        data = self._load_npz(row)
        target = float(row["target"])
        target_norm = (target - self.target_mean) / self.target_std

        layers = []
        num_layers = int(np.asarray(data["num_layers"]))
        for layer_id in range(num_layers):
            prefix = f"layer_{layer_id}"
            components = []
            num_components = int(np.asarray(data[f"{prefix}_num_components"]))
            for component_id in range(num_components):
                comp_prefix = f"{prefix}_component_{component_id}"
                components.append(
                    {
                        "component_id": component_id,
                        "verts": torch.from_numpy(data[f"{comp_prefix}_verts"].astype(np.float32)),
                        "faces": torch.from_numpy(data[f"{comp_prefix}_faces"].astype(np.int64)),
                        "normals": torch.from_numpy(data[f"{comp_prefix}_normals"].astype(np.float32)),
                        "x": torch.from_numpy(data[f"{comp_prefix}_x"].astype(np.float32)),
                        "surface_area": _scalar_tensor(data[f"{comp_prefix}_surface_area"]),
                        "enclosed_volume": _scalar_tensor(data[f"{comp_prefix}_enclosed_volume"]),
                        "mean_abs_grad_rho": _scalar_tensor(data[f"{comp_prefix}_mean_abs_grad_rho"]),
                        "mesh_ops": _component_mesh_ops(data, comp_prefix),
                    }
                )
            layers.append(
                {
                    "layer_id": layer_id,
                    "tau": _scalar_tensor(data[f"{prefix}_tau"]),
                    "surface_area": _scalar_tensor(data[f"{prefix}_surface_area"]),
                    "enclosed_volume": _scalar_tensor(data[f"{prefix}_enclosed_volume"]),
                    "mean_abs_grad_rho": _scalar_tensor(data[f"{prefix}_mean_abs_grad_rho"]),
                    "components": components,
                }
            )

        return {
            "mol_id": row["mol_id"],
            "layers": layers,
            "taus": torch.from_numpy(data["taus"].astype(np.float32)),
            "atom_coords": torch.from_numpy(data["atom_coords"].astype(np.float32)),
            "atom_types": torch.from_numpy(data["atom_types"].astype(np.int64)),
            "target": torch.tensor(target, dtype=torch.float32),
            "target_norm": torch.tensor(target_norm, dtype=torch.float32),
            "meta": row,
        }


def multi_iso_collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if len(samples) != 1:
        raise ValueError("MultiIsoDataset collate only supports batch_size=1 for variable-size multi-mesh samples.")
    sample = dict(samples[0])
    sample["mol_id"] = [sample["mol_id"]]
    sample["target"] = sample["target"].view(1)
    sample["target_norm"] = sample["target_norm"].view(1)
    return sample
