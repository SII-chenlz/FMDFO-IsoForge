from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from src.data.multi_isosurface import (
    MultiIsoComponent,
    MultiIsoLayer,
    MultiIsoSample,
    multi_iso_manifest_row,
    save_multi_iso_npz,
)
from src.utils.io import write_json, write_jsonl


def _tetra_component(tau: float, scale: float) -> MultiIsoComponent:
    verts = scale * np.asarray(
        [
            [1.0, 0.0, -0.5],
            [-1.0, 0.0, -0.5],
            [0.0, 1.0, 0.5],
            [0.0, -1.0, 0.5],
        ],
        dtype=np.float32,
    )
    faces = np.asarray([[0, 2, 3], [1, 3, 2], [0, 1, 2], [0, 3, 1]], dtype=np.int64)
    normals = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    tau_col = np.full((len(verts), 1), tau, dtype=np.float32)
    grad_col = np.full((len(verts), 1), 0.5 + tau, dtype=np.float32)
    x = np.concatenate([verts, normals.astype(np.float32), tau_col, grad_col], axis=1)
    return MultiIsoComponent(
        component_id=0,
        verts=verts,
        faces=faces,
        normals=normals.astype(np.float32),
        x=x.astype(np.float32),
        surface_area=float(1.0 + scale),
        enclosed_volume=float(scale**3),
        mean_abs_grad_rho=float(0.5 + tau),
    )


def _sample(scale_shift: float = 0.0) -> MultiIsoSample:
    taus = np.asarray([0.5, 0.25], dtype=np.float32)
    layers = []
    for layer_id, tau in enumerate(taus):
        scale = 1.0 + scale_shift + 0.2 * layer_id
        comp = _tetra_component(float(tau), scale)
        layers.append(
            MultiIsoLayer(
                layer_id=layer_id,
                tau=float(tau),
                components=[comp],
                surface_area=comp.surface_area,
                enclosed_volume=comp.enclosed_volume,
                mean_abs_grad_rho=comp.mean_abs_grad_rho,
            )
        )
    return MultiIsoSample(taus=taus, layers=layers, feature_version="grad")


def _write_processed(processed_dir):
    mesh_dir = processed_dir / "meshes"
    rows = []
    split_payload = {"train": ["mol_train"], "val": ["mol_val"], "test": ["mol_val"]}
    targets = {"mol_train": -2.0, "mol_val": -1.0}
    for mol_id, split, shift in [("mol_train", "train", 0.0), ("mol_val", "val", 0.1)]:
        sample = _sample(shift)
        mesh_path = mesh_dir / f"{mol_id}.npz"
        atom_coords = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32)
        atom_types = np.asarray([1], dtype=np.int64)
        save_multi_iso_npz(
            mesh_path,
            sample,
            atom_coords=atom_coords,
            atom_types=atom_types,
            target=targets[mol_id],
            cache_mesh_ops=True,
            mesh_ops_backend="dense",
        )
        rows.append(
            multi_iso_manifest_row(
                mol_id=mol_id,
                split=split,
                mesh_path=f"meshes/{mol_id}.npz",
                target=targets[mol_id],
                sample=sample,
                num_atoms=1,
            )
        )
        if split == "val":
            test_row = dict(rows[-1])
            test_row["split"] = "test"
            rows.append(test_row)
    write_jsonl(rows, processed_dir / "manifest.jsonl")
    write_json(split_payload, processed_dir / "split.json")
    write_json({"target_index": 5, "target_name": "Total", "mean": -2.0, "std": 1.0}, processed_dir / "target_stats.json")


def test_train_saves_best_by_val_mae_and_eval_loads_checkpoint(tmp_path):
    processed_dir = tmp_path / "processed"
    run_dir = tmp_path / "run"
    cfg = tmp_path / "multi_iso_dynamics.yaml"
    eval_out = tmp_path / "eval.json"
    _write_processed(processed_dir)

    cfg.write_text(
        "\n".join(
            [
                "data:",
                f"  processed_dir: {processed_dir}",
                "model:",
                "  input_dim: 8",
                "  hidden_dim: 8",
                "  num_blocks: 1",
                "  inner_prod_features: false",
                "  cmlp_modulate: true",
                "  cmlp_nlayers: 1",
                "  num_dynamics_bases: 2",
                "  control_hidden_dim: 8",
                "  aggregation_dim: 8",
                "  readout_hidden_dim: 8",
                "  weight_mode: electron_mass",
                "train:",
                f"  run_dir: {run_dir}",
                "  device: cpu",
                "  seed: 0",
                "  epochs: 1",
                "  batch_size: 1",
                "  num_workers: 0",
                "  lr: 0.001",
                "  weight_decay: 0.0",
                "  grad_clip: 0.0",
                "  loss: huber",
                "  huber_delta: 1.0",
                "  lambda_dyn: 0.01",
                "  lambda_dyn_warmup_epochs: 1",
                "  lambda_dyn_ramp_epochs: 1",
                "  lr_scheduler: plateau",
                "  plateau_factor: 0.5",
                "  plateau_patience: 1",
                "  plateau_min_lr: 0.000001",
                "eval:",
                f"  checkpoint: {run_dir / 'best.pt'}",
                "  split: test",
                "  device: cpu",
                "  lambda_dyn: 0.01",
                "runtime:",
                "  mesh_ops_backend: dense",
            ]
        )
    )

    subprocess.run([sys.executable, "scripts/run_multi_iso.py", "train", "--config", str(cfg)], check=True)
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "last.pt").exists()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert "best_val_mae" in metrics
    assert len(metrics["history"]) == 1
    assert metrics["history"][0]["val_mae"] == metrics["best_val_mae"]
    assert metrics["history"][0]["lambda_dyn"] == 0.0

    subprocess.run([sys.executable, "scripts/run_multi_iso.py", "eval", "--config", str(cfg), "--out", str(eval_out)], check=True)
    eval_metrics = json.loads(eval_out.read_text())
    assert {"mae", "rmse", "r2", "loss", "loss_reg", "loss_dyn"}.issubset(eval_metrics)
