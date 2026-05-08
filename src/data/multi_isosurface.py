from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.mesh_ops import construct_mesh_operator_cache
from src.data.isosurface import (
    IsoSurface,
    attach_density_derivatives,
    build_vertex_features,
    extract_isosurface_mesh,
    find_mesh_components,
    reconstruct_density_grid,
    select_thresholds_shell_mass_quantile,
    smooth_density_grid,
)


@dataclass
class MultiIsoComponent:
    component_id: int
    verts: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    x: np.ndarray
    surface_area: float
    enclosed_volume: float
    mean_abs_grad_rho: float


@dataclass
class MultiIsoLayer:
    layer_id: int
    tau: float
    components: list[MultiIsoComponent]
    surface_area: float
    enclosed_volume: float
    mean_abs_grad_rho: float


@dataclass
class MultiIsoSample:
    taus: np.ndarray
    layers: list[MultiIsoLayer]
    feature_version: str


def mesh_surface_area(verts: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    tri = verts[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return float(0.5 * np.linalg.norm(cross, axis=1).sum())


def mesh_enclosed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    tri = verts[faces].astype(np.float64)
    signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    return float(abs(signed.sum()))


def _clip_taus_to_grid_range(taus: np.ndarray, density: np.ndarray) -> np.ndarray:
    dmin = float(np.min(density))
    dmax = float(np.max(density))
    if not dmin < dmax:
        raise ValueError("Density grid has degenerate value range.")
    eps = max(1e-8, 1e-6 * (dmax - dmin))
    return np.clip(taus.astype(np.float32), dmin + eps, dmax - eps).astype(np.float32)


def _component_surface(surface: IsoSurface, component: dict[str, np.ndarray], component_id: int) -> IsoSurface:
    vert_idx = component["vert_idx"]
    return IsoSurface(
        verts=surface.verts[vert_idx].astype(np.float32),
        faces=component["faces"].astype(np.int64),
        normals=surface.normals[vert_idx].astype(np.float32),
        tau=float(surface.tau),
        num_components=1,
        kept_largest_component=False,
        grad_rho=None if surface.grad_rho is None else surface.grad_rho[vert_idx].astype(np.float32),
        abs_grad_rho=None if surface.abs_grad_rho is None else surface.abs_grad_rho[vert_idx].astype(np.float32),
        laplacian_rho=None
        if surface.laplacian_rho is None
        else surface.laplacian_rho[vert_idx].astype(np.float32),
    )


def _layer_from_surface(
    surface: IsoSurface,
    layer_id: int,
    min_component_vertices: int,
    feature_version: str,
) -> MultiIsoLayer:
    components = find_mesh_components(surface.verts, surface.faces, min_vertices=min_component_vertices)
    if not components:
        raise ValueError(f"No connected component survived filtering for layer_id={layer_id}.")

    out_components: list[MultiIsoComponent] = []
    for component_id, component in enumerate(components):
        comp_surface = _component_surface(surface, component, component_id=component_id)
        x = build_vertex_features(comp_surface, feature_version=feature_version)
        area = mesh_surface_area(comp_surface.verts, comp_surface.faces)
        volume = mesh_enclosed_volume(comp_surface.verts, comp_surface.faces)
        if comp_surface.abs_grad_rho is None or len(comp_surface.abs_grad_rho) == 0:
            mean_abs_grad = 0.0
        else:
            mean_abs_grad = float(np.mean(comp_surface.abs_grad_rho))
        out_components.append(
            MultiIsoComponent(
                component_id=component_id,
                verts=comp_surface.verts,
                faces=comp_surface.faces,
                normals=comp_surface.normals,
                x=x,
                surface_area=area,
                enclosed_volume=volume,
                mean_abs_grad_rho=mean_abs_grad,
            )
        )

    surface_area = float(sum(comp.surface_area for comp in out_components))
    enclosed_volume = float(sum(comp.enclosed_volume for comp in out_components))
    if surface_area > 0.0:
        mean_abs_grad_rho = float(
            sum(comp.mean_abs_grad_rho * comp.surface_area for comp in out_components) / surface_area
        )
    else:
        mean_abs_grad_rho = float(np.mean([comp.mean_abs_grad_rho for comp in out_components]))
    return MultiIsoLayer(
        layer_id=layer_id,
        tau=float(surface.tau),
        components=out_components,
        surface_area=surface_area,
        enclosed_volume=enclosed_volume,
        mean_abs_grad_rho=mean_abs_grad_rho,
    )


def select_multi_iso_taus(
    coords: np.ndarray,
    densities: np.ndarray,
    tau_strategy: str = "shell_mass_quantile",
    num_levels: int = 7,
    quantiles: list[float] | np.ndarray | None = None,
    smooth_sigma: float = 0.5,
) -> np.ndarray:
    grid = reconstruct_density_grid(coords, densities)
    grid = smooth_density_grid(grid, sigma_bohr=smooth_sigma)
    if tau_strategy != "shell_mass_quantile":
        raise ValueError(f"Unsupported tau_strategy={tau_strategy!r}.")
    if quantiles is None:
        quantiles = np.linspace(0.1, 0.9, num_levels, dtype=np.float32)
    if len(quantiles) != num_levels:
        raise ValueError(f"Expected {num_levels} quantiles, got {len(quantiles)}.")
    voxel_volume = float(np.prod(grid.spacing))
    taus = select_thresholds_shell_mass_quantile(
        grid.density.reshape(-1),
        quantiles=quantiles,
        voxel_volume=voxel_volume,
    )
    return _clip_taus_to_grid_range(taus, grid.density)


def extract_multi_isosurfaces(
    coords: np.ndarray,
    densities: np.ndarray,
    taus: list[float] | np.ndarray | None = None,
    tau_strategy: str = "shell_mass_quantile",
    num_levels: int = 7,
    quantiles: list[float] | np.ndarray | None = None,
    smooth_sigma: float = 0.5,
    min_component_vertices: int = 10,
    feature_version: str = "grad",
) -> MultiIsoSample:
    if feature_version not in {"base", "grad", "grad_lap"}:
        raise ValueError(f"Unsupported feature_version={feature_version!r}.")

    grid = reconstruct_density_grid(coords, densities)
    grid = smooth_density_grid(grid, sigma_bohr=smooth_sigma)
    if taus is None:
        if quantiles is None:
            quantiles = np.linspace(0.1, 0.9, num_levels, dtype=np.float32)
        if len(quantiles) != num_levels:
            raise ValueError(f"Expected {num_levels} quantiles, got {len(quantiles)}.")
        if tau_strategy != "shell_mass_quantile":
            raise ValueError(f"Unsupported tau_strategy={tau_strategy!r}.")
        voxel_volume = float(np.prod(grid.spacing))
        taus_arr = select_thresholds_shell_mass_quantile(
            grid.density.reshape(-1),
            quantiles=quantiles,
            voxel_volume=voxel_volume,
        )
    else:
        taus_arr = np.asarray(taus, dtype=np.float32)
        num_levels = len(taus_arr)

    taus_arr = _clip_taus_to_grid_range(taus_arr, grid.density)
    layers: list[MultiIsoLayer] = []
    for layer_id, tau in enumerate(taus_arr):
        verts, faces, normals = extract_isosurface_mesh(grid, tau=float(tau))
        surface = IsoSurface(
            verts=verts,
            faces=faces,
            normals=normals,
            tau=float(tau),
            num_components=0,
            kept_largest_component=False,
        )
        surface = attach_density_derivatives(
            surface,
            grid,
            include_laplacian=feature_version == "grad_lap",
        )
        layers.append(
            _layer_from_surface(
                surface,
                layer_id=layer_id,
                min_component_vertices=min_component_vertices,
                feature_version=feature_version,
            )
        )

    return MultiIsoSample(taus=taus_arr.astype(np.float32), layers=layers, feature_version=feature_version)


def multi_iso_manifest_row(
    mol_id: str,
    split: str,
    mesh_path: str,
    target: float,
    sample: MultiIsoSample,
    num_atoms: int,
) -> dict[str, Any]:
    return {
        "mol_id": str(mol_id),
        "split": split,
        "mesh_path": mesh_path,
        "target": float(target),
        "feature_version": sample.feature_version,
        "taus": [float(tau) for tau in sample.taus],
        "num_layers": len(sample.layers),
        "num_atoms": int(num_atoms),
        "layers": [
            {
                "layer_id": int(layer.layer_id),
                "tau": float(layer.tau),
                "surface_area": float(layer.surface_area),
                "enclosed_volume": float(layer.enclosed_volume),
                "mean_abs_grad_rho": float(layer.mean_abs_grad_rho),
                "num_components": len(layer.components),
                "components": [
                    {
                        "component_id": int(comp.component_id),
                        "num_vertices": int(len(comp.verts)),
                        "num_faces": int(len(comp.faces)),
                        "surface_area": float(comp.surface_area),
                        "enclosed_volume": float(comp.enclosed_volume),
                        "mean_abs_grad_rho": float(comp.mean_abs_grad_rho),
                    }
                    for comp in layer.components
                ],
            }
            for layer in sample.layers
        ],
    }


def multi_iso_npz_arrays(
    sample: MultiIsoSample,
    atom_coords: np.ndarray,
    atom_types: np.ndarray,
    target: float,
    cache_mesh_ops: bool = False,
    mesh_ops_backend: str = "auto",
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "num_layers": np.asarray(len(sample.layers), dtype=np.int64),
        "taus": sample.taus.astype(np.float32),
        "atom_coords": np.asarray(atom_coords, dtype=np.float32),
        "atom_types": np.asarray(atom_types, dtype=np.int64),
        "target": np.asarray(target, dtype=np.float32),
        "feature_version": np.asarray(sample.feature_version),
    }
    for layer in sample.layers:
        prefix = f"layer_{layer.layer_id}"
        arrays[f"{prefix}_tau"] = np.asarray(layer.tau, dtype=np.float32)
        arrays[f"{prefix}_surface_area"] = np.asarray(layer.surface_area, dtype=np.float32)
        arrays[f"{prefix}_enclosed_volume"] = np.asarray(layer.enclosed_volume, dtype=np.float32)
        arrays[f"{prefix}_mean_abs_grad_rho"] = np.asarray(layer.mean_abs_grad_rho, dtype=np.float32)
        arrays[f"{prefix}_num_components"] = np.asarray(len(layer.components), dtype=np.int64)
        for comp in layer.components:
            comp_prefix = f"{prefix}_component_{comp.component_id}"
            arrays[f"{comp_prefix}_verts"] = comp.verts.astype(np.float32)
            arrays[f"{comp_prefix}_faces"] = comp.faces.astype(np.int64)
            arrays[f"{comp_prefix}_normals"] = comp.normals.astype(np.float32)
            arrays[f"{comp_prefix}_x"] = comp.x.astype(np.float32)
            arrays[f"{comp_prefix}_surface_area"] = np.asarray(comp.surface_area, dtype=np.float32)
            arrays[f"{comp_prefix}_enclosed_volume"] = np.asarray(comp.enclosed_volume, dtype=np.float32)
            arrays[f"{comp_prefix}_mean_abs_grad_rho"] = np.asarray(comp.mean_abs_grad_rho, dtype=np.float32)
            if cache_mesh_ops:
                op_cache = construct_mesh_operator_cache(
                    torch.from_numpy(comp.verts.astype(np.float32)),
                    torch.from_numpy(comp.faces.astype(np.int64)),
                    backend=mesh_ops_backend,
                    high_precision=True,
                )
                arrays[f"{comp_prefix}_ops_backend"] = np.asarray(str(op_cache["backend"]))
                arrays[f"{comp_prefix}_vertex_mass"] = op_cache["vertex_mass"].numpy().astype(np.float32)
                arrays[f"{comp_prefix}_G"] = op_cache["G"].numpy().astype(np.float32)
                arrays[f"{comp_prefix}_M"] = op_cache["M"].numpy().astype(np.float32)
                if "lap_indices" in op_cache:
                    arrays[f"{comp_prefix}_lap_indices"] = op_cache["lap_indices"].numpy().astype(np.int64)
                    arrays[f"{comp_prefix}_lap_values"] = op_cache["lap_values"].numpy().astype(np.float32)
                if "stiffness" in op_cache:
                    arrays[f"{comp_prefix}_stiffness"] = op_cache["stiffness"].numpy().astype(np.float32)
    return arrays


def multi_iso_npz_bytes(
    sample: MultiIsoSample,
    atom_coords: np.ndarray,
    atom_types: np.ndarray,
    target: float,
    cache_mesh_ops: bool = False,
    mesh_ops_backend: str = "auto",
) -> bytes:
    arrays = multi_iso_npz_arrays(
        sample,
        atom_coords=atom_coords,
        atom_types=atom_types,
        target=target,
        cache_mesh_ops=cache_mesh_ops,
        mesh_ops_backend=mesh_ops_backend,
    )
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def save_multi_iso_npz(
    path: str | Path,
    sample: MultiIsoSample,
    atom_coords: np.ndarray,
    atom_types: np.ndarray,
    target: float,
    cache_mesh_ops: bool = False,
    mesh_ops_backend: str = "auto",
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = multi_iso_npz_arrays(
        sample,
        atom_coords=atom_coords,
        atom_types=atom_types,
        target=target,
        cache_mesh_ops=cache_mesh_ops,
        mesh_ops_backend=mesh_ops_backend,
    )
    np.savez_compressed(path, **arrays)
