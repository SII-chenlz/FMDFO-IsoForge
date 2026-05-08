from __future__ import annotations

import numpy as np

from src.data.isosurface import (
    attach_density_derivatives,
    build_vertex_features,
    extract_isosurface,
    reconstruct_density_grid,
    select_thresholds_shell_mass_quantile,
)
from src.data.packed_cache import PackedSampleWriter
from src.data.multi_iso_dataset import MultiIsoDataset, multi_iso_collate
from src.data.multi_isosurface import (
    extract_multi_isosurfaces,
    multi_iso_manifest_row,
    multi_iso_npz_bytes,
    save_multi_iso_npz,
)
from src.utils.io import write_json, write_jsonl


def _sphere_density():
    xs = np.linspace(-1.5, 1.5, 24, dtype=np.float32)
    grid = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1)
    density = np.exp(-np.sum(grid**2, axis=-1)).astype(np.float32)
    coords = grid.reshape(-1, 3)
    dens = density.reshape(-1)
    mask = dens > 1e-4
    return coords[mask], dens[mask]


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


def test_single_isosurface_features_and_shell_mass_thresholds():
    coords, dens = _sphere_density()
    surface = extract_isosurface(coords, dens, tau=0.3, smooth_sigma=0.0, min_component_vertices=10)
    density_grid = reconstruct_density_grid(coords, dens)
    surface = attach_density_derivatives(surface, density_grid, include_laplacian=True)

    x_base = build_vertex_features(surface)
    x_grad = build_vertex_features(surface, feature_version="grad")
    x_grad_lap = build_vertex_features(surface, feature_version="grad_lap")
    assert surface.verts.shape[1] == 3
    assert surface.faces.shape[1] == 3
    assert x_base.shape == (len(surface.verts), 7)
    assert x_grad.shape == (len(surface.verts), 8)
    assert x_grad_lap.shape == (len(surface.verts), 9)
    assert np.all(np.isfinite(x_grad_lap))
    assert np.all(x_grad[:, -1] >= 0.0)

    thresholds = select_thresholds_shell_mass_quantile(np.array([10.0, 2.0, 1.0], dtype=np.float32), [0.5, 0.9])
    assert thresholds.shape == (2,)
    assert thresholds[0] >= thresholds[1]
    assert thresholds[0] > np.quantile(np.array([10.0, 2.0, 1.0], dtype=np.float32), 0.5)


def test_multi_isosurface_components_cache_and_dataset(tmp_path):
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

    processed_dir = tmp_path / "processed_multi_iso_dynamics"
    cache_path = processed_dir / "meshes" / "mol0.npz"
    atom_coords = np.array([[-1.1, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float32)
    atom_types = np.array([1, 1], dtype=np.int64)
    save_multi_iso_npz(
        cache_path,
        sample,
        atom_coords=atom_coords,
        atom_types=atom_types,
        target=-3.0,
        cache_mesh_ops=True,
        mesh_ops_backend="dense",
    )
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

    item = MultiIsoDataset(processed_dir, split="train")[0]
    assert item["mol_id"] == "mol0"
    assert item["target_norm"].item() == -0.5
    assert item["taus"].shape == (2,)
    assert len(item["layers"]) == 2
    assert item["atom_coords"].shape == (2, 3)
    assert item["layers"][0]["components"][0]["x"].shape[1] == 8
    mesh_ops = item["layers"][0]["components"][0]["mesh_ops"]
    assert mesh_ops is not None
    assert mesh_ops["vertex_mass"].shape[0] == item["layers"][0]["components"][0]["verts"].shape[0]
    assert mesh_ops["G"].shape[1] == item["layers"][0]["components"][0]["verts"].shape[0]
    assert mesh_ops["M"].shape[0] == mesh_ops["G"].shape[0]
    assert "stiffness" in mesh_ops or "lap_indices" in mesh_ops

    batch = multi_iso_collate([item])
    assert batch["mol_id"] == ["mol0"]
    assert batch["target"].shape == (1,)


def test_packed_cache_dataset_reads_sqlite_blob(tmp_path):
    coords, dens = _sphere_density()
    sample = extract_multi_isosurfaces(
        coords,
        dens,
        tau_strategy="shell_mass_quantile",
        num_levels=1,
        quantiles=[0.50],
        smooth_sigma=0.0,
        min_component_vertices=10,
        feature_version="grad",
    )
    processed_dir = tmp_path / "processed_packed"
    atom_coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    atom_types = np.array([1], dtype=np.int64)
    payload = multi_iso_npz_bytes(
        sample,
        atom_coords=atom_coords,
        atom_types=atom_types,
        target=-1.0,
        cache_mesh_ops=True,
        mesh_ops_backend="dense",
    )
    with PackedSampleWriter(processed_dir / "samples.sqlite") as writer:
        writer.write("mol_packed", payload)
    row = multi_iso_manifest_row(
        mol_id="mol_packed",
        split="train",
        mesh_path="",
        target=-1.0,
        sample=sample,
        num_atoms=len(atom_types),
    )
    row["storage"] = "sqlite"
    row["cache_path"] = "samples.sqlite"
    write_jsonl([row], processed_dir / "manifest.jsonl")
    write_json({"train": ["mol_packed"], "val": [], "test": []}, processed_dir / "split.json")
    write_json({"target_index": 5, "target_name": "Total", "mean": -1.0, "std": 1.0}, processed_dir / "target_stats.json")

    item = MultiIsoDataset(processed_dir, split="train")[0]
    assert item["mol_id"] == "mol_packed"
    assert item["layers"][0]["components"][0]["mesh_ops"]["G"].ndim == 2
