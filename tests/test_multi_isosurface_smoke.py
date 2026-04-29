from __future__ import annotations

import numpy as np

from src.data.multi_iso_dataset import MultiIsoDataset, multi_iso_collate
from src.data.multi_isosurface import (
    extract_multi_isosurfaces,
    multi_iso_manifest_row,
    save_multi_iso_npz,
)
from src.utils.io import write_json, write_jsonl


def _two_blob_density():
    xs = np.linspace(-2.5, 2.5, 32, dtype=np.float32)
    grid = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1)
    r2_a = np.sum((grid - np.array([-1.1, 0.0, 0.0], dtype=np.float32)) ** 2, axis=-1)
    r2_b = np.sum((grid - np.array([1.1, 0.0, 0.0], dtype=np.float32)) ** 2, axis=-1)
    density = (np.exp(-r2_a / 0.18) + np.exp(-r2_b / 0.18)).astype(np.float32)
    coords = grid.reshape(-1, 3)
    dens = density.reshape(-1)
    mask = dens > 1e-5
    return coords[mask], dens[mask]


def test_extract_multi_isosurfaces_keeps_components():
    coords, dens = _two_blob_density()
    sample = extract_multi_isosurfaces(
        coords,
        dens,
        tau_strategy="shell_mass_quantile",
        num_levels=2,
        quantiles=[0.20, 0.50],
        smooth_sigma=0.0,
        min_component_vertices=10,
        feature_version="grad",
    )

    assert sample.feature_version == "grad"
    assert sample.taus.shape == (2,)
    assert sample.taus[0] >= sample.taus[1]
    assert len(sample.layers) == 2
    assert any(len(layer.components) > 1 for layer in sample.layers)
    for layer in sample.layers:
        assert layer.surface_area > 0.0
        assert layer.mean_abs_grad_rho >= 0.0
        for component in layer.components:
            assert component.verts.shape[1] == 3
            assert component.faces.shape[1] == 3
            assert component.x.shape == (len(component.verts), 8)


def test_multi_iso_cache_and_dataset(tmp_path):
    coords, dens = _two_blob_density()
    sample = extract_multi_isosurfaces(
        coords,
        dens,
        tau_strategy="shell_mass_quantile",
        num_levels=2,
        quantiles=[0.20, 0.50],
        smooth_sigma=0.0,
        min_component_vertices=10,
        feature_version="grad",
    )

    processed_dir = tmp_path / "processed_multi_iso_dynamics"
    cache_path = processed_dir / "meshes" / "mol0.npz"
    atom_coords = np.array([[-1.1, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float32)
    atom_types = np.array([1, 1], dtype=np.int64)
    save_multi_iso_npz(cache_path, sample, atom_coords=atom_coords, atom_types=atom_types, target=-3.0)
    row = multi_iso_manifest_row(
        mol_id="mol0",
        split="train",
        mesh_path="meshes/mol0.npz",
        target=-3.0,
        sample=sample,
        num_atoms=len(atom_types),
    )
    write_jsonl([row], processed_dir / "manifest.jsonl")
    write_json({"train": ["mol0"], "val": [], "test": []}, processed_dir / "split.json")
    write_json({"target_index": 5, "target_name": "Total", "mean": -2.0, "std": 2.0}, processed_dir / "target_stats.json")

    dataset = MultiIsoDataset(processed_dir, split="train")
    item = dataset[0]
    assert item["mol_id"] == "mol0"
    assert item["target_norm"].item() == -0.5
    assert item["taus"].shape == (2,)
    assert len(item["layers"]) == 2
    assert item["atom_coords"].shape == (2, 3)
    assert item["layers"][0]["components"][0]["x"].shape[1] == 8

    batch = multi_iso_collate([item])
    assert batch["mol_id"] == ["mol0"]
    assert batch["target"].shape == (1,)
