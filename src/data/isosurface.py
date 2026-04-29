from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes


@dataclass
class DensityGrid:
    density: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray


@dataclass
class IsoSurface:
    verts: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    tau: float
    num_components: int
    kept_largest_component: bool
    grad_rho: np.ndarray | None = None
    abs_grad_rho: np.ndarray | None = None
    laplacian_rho: np.ndarray | None = None


def _infer_axis_spacing(vals: np.ndarray, decimals: int = 3) -> float:
    unique = np.unique(np.round(vals, decimals))
    if len(unique) < 2:
        raise ValueError("Cannot infer grid spacing from fewer than two unique coordinates.")
    diffs = np.diff(unique)
    diffs = diffs[diffs > 1e-6]
    if len(diffs) == 0:
        raise ValueError("Cannot infer grid spacing: coordinate gaps are degenerate.")
    return float(np.min(diffs))


def reconstruct_density_grid(coords: np.ndarray, densities: np.ndarray) -> DensityGrid:
    coords = np.asarray(coords, dtype=np.float64)
    densities = np.asarray(densities, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {coords.shape}")
    if len(coords) != len(densities):
        raise ValueError("coords and densities must have the same length.")

    origin = coords.min(axis=0).astype(np.float32)
    spacing = np.array([_infer_axis_spacing(coords[:, d]) for d in range(3)], dtype=np.float32)
    shape = np.round((coords.max(axis=0) - origin) / spacing).astype(int) + 1
    grid = np.zeros(tuple(shape.tolist()), dtype=np.float32)

    idx = np.round((coords - origin) / spacing).astype(int)
    for d in range(3):
        idx[:, d] = np.clip(idx[:, d], 0, shape[d] - 1)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = densities
    return DensityGrid(density=grid, origin=origin, spacing=spacing)


def smooth_density_grid(grid: DensityGrid, sigma_bohr: float = 0.5) -> DensityGrid:
    if sigma_bohr <= 0.0:
        return grid
    sigma_vox = sigma_bohr / grid.spacing
    smoothed = gaussian_filter(grid.density.astype(np.float64), sigma=sigma_vox).astype(np.float32)
    return DensityGrid(density=smoothed, origin=grid.origin.copy(), spacing=grid.spacing.copy())


def _fd_gradient_at_voxcoords(
    density: np.ndarray,
    spacing: np.ndarray,
    vox_coords: np.ndarray,
    delta: float = 0.5,
) -> np.ndarray:
    grad = np.zeros_like(vox_coords, dtype=np.float32)
    for d in range(3):
        c_p = vox_coords.copy()
        c_m = vox_coords.copy()
        c_p[:, d] += delta
        c_m[:, d] -= delta
        kwargs: dict[str, Any] = {"order": 1, "mode": "constant", "cval": 0.0}
        v_p = map_coordinates(density, c_p.T, **kwargs)
        v_m = map_coordinates(density, c_m.T, **kwargs)
        grad[:, d] = (v_p - v_m) / (2.0 * delta * spacing[d])
    return grad


def sample_density_gradient(grid: DensityGrid, points: np.ndarray, delta: float = 0.5) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")
    vox_coords = (points - grid.origin) / grid.spacing
    return _fd_gradient_at_voxcoords(grid.density, grid.spacing, vox_coords, delta=delta).astype(np.float32)


def sample_density_laplacian(grid: DensityGrid, points: np.ndarray, delta: float = 0.5) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {points.shape}")

    vox_coords = (points - grid.origin) / grid.spacing
    kwargs: dict[str, Any] = {"order": 1, "mode": "constant", "cval": 0.0}
    center = map_coordinates(grid.density, vox_coords.T, **kwargs)
    laplacian = np.zeros(len(points), dtype=np.float32)
    for d in range(3):
        c_p = vox_coords.copy()
        c_m = vox_coords.copy()
        c_p[:, d] += delta
        c_m[:, d] -= delta
        v_p = map_coordinates(grid.density, c_p.T, **kwargs)
        v_m = map_coordinates(grid.density, c_m.T, **kwargs)
        step = delta * float(grid.spacing[d])
        laplacian += ((v_p - 2.0 * center + v_m) / (step * step)).astype(np.float32)
    return laplacian.astype(np.float32)


def attach_density_derivatives(
    surface: IsoSurface,
    grid: DensityGrid,
    include_laplacian: bool = False,
    delta: float = 0.5,
) -> IsoSurface:
    grad_rho = sample_density_gradient(grid, surface.verts, delta=delta)
    abs_grad_rho = np.linalg.norm(grad_rho, axis=1).astype(np.float32)
    laplacian_rho = None
    if include_laplacian:
        laplacian_rho = sample_density_laplacian(grid, surface.verts, delta=delta)
    return replace(
        surface,
        grad_rho=grad_rho,
        abs_grad_rho=abs_grad_rho,
        laplacian_rho=laplacian_rho,
    )


def select_thresholds_shell_mass_quantile(
    densities: np.ndarray,
    quantiles: list[float] | np.ndarray,
    voxel_volume: float = 1.0,
) -> np.ndarray:
    densities = np.asarray(densities, dtype=np.float64).reshape(-1)
    quantiles_arr = np.asarray(quantiles, dtype=np.float64)
    if densities.size == 0:
        raise ValueError("densities must be non-empty.")
    if np.any((quantiles_arr <= 0.0) | (quantiles_arr >= 1.0)):
        raise ValueError("quantiles must be strictly between 0 and 1.")
    if voxel_volume <= 0.0:
        raise ValueError("voxel_volume must be positive.")

    positive = densities[densities > 0.0]
    if positive.size == 0:
        raise ValueError("densities must contain at least one positive value.")

    rho_desc = np.sort(positive)[::-1]
    cumulative_mass = np.cumsum(rho_desc * float(voxel_volume))
    total_mass = float(cumulative_mass[-1])
    targets = quantiles_arr * total_mass
    thresholds = np.interp(targets, cumulative_mass, rho_desc)
    return thresholds.astype(np.float32)


def extract_isosurface_mesh(grid: DensityGrid, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dmin = float(np.min(grid.density))
    dmax = float(np.max(grid.density))
    if not (dmin < tau < dmax):
        raise ValueError(f"tau={tau} is outside density range ({dmin}, {dmax}).")

    verts_mc, faces_mc, normals_mc, _ = marching_cubes(
        grid.density,
        level=float(tau),
        spacing=tuple(grid.spacing.tolist()),
        allow_degenerate=False,
    )
    verts = verts_mc.astype(np.float32) + grid.origin
    faces = faces_mc.astype(np.int64)
    normals = normals_mc.astype(np.float32)

    if len(verts) > 0:
        n_sample = min(32, len(verts))
        rng = np.random.default_rng(0)
        idx = rng.choice(len(verts), n_sample, replace=False)
        vox = (verts[idx] - grid.origin) / grid.spacing
        grad = _fd_gradient_at_voxcoords(grid.density, grid.spacing, vox)
        if float((normals[idx] * grad).sum(axis=1).mean()) < 0.0:
            normals = -normals

    return verts, faces, normals


def find_mesh_components(verts: np.ndarray, faces: np.ndarray, min_vertices: int = 10) -> list[dict[str, np.ndarray]]:
    n_verts = len(verts)
    if n_verts == 0 or len(faces) == 0:
        return []

    src = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    dst = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    data = np.ones(len(src), dtype=np.float32)
    adj = csr_matrix((data, (src, dst)), shape=(n_verts, n_verts))
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)

    components: list[dict[str, np.ndarray]] = []
    for comp_id in range(n_comp):
        vert_idx = np.where(labels == comp_id)[0]
        if len(vert_idx) < min_vertices:
            continue
        mask = labels == comp_id
        face_mask = mask[faces[:, 0]] & mask[faces[:, 1]] & mask[faces[:, 2]]
        comp_faces = faces[face_mask]
        remap = np.full(n_verts, -1, dtype=np.int64)
        remap[vert_idx] = np.arange(len(vert_idx), dtype=np.int64)
        components.append({"vert_idx": vert_idx.astype(np.int64), "faces": remap[comp_faces]})
    return components


def keep_largest_component(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    min_vertices: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    components = find_mesh_components(verts, faces, min_vertices=min_vertices)
    if not components:
        raise ValueError("No connected mesh component survived min_vertices filtering.")
    largest = max(components, key=lambda c: len(c["vert_idx"]))
    vi = largest["vert_idx"]
    kept_largest = len(components) > 1
    return verts[vi], largest["faces"], normals[vi], len(components), kept_largest


def extract_isosurface(
    coords: np.ndarray,
    densities: np.ndarray,
    tau: float,
    smooth_sigma: float = 0.5,
    min_component_vertices: int = 10,
) -> IsoSurface:
    grid = reconstruct_density_grid(coords, densities)
    grid = smooth_density_grid(grid, sigma_bohr=smooth_sigma)
    verts, faces, normals = extract_isosurface_mesh(grid, tau=tau)
    verts, faces, normals, num_components, kept_largest = keep_largest_component(
        verts, faces, normals, min_vertices=min_component_vertices
    )
    return IsoSurface(
        verts=verts.astype(np.float32),
        faces=faces.astype(np.int64),
        normals=normals.astype(np.float32),
        tau=float(tau),
        num_components=int(num_components),
        kept_largest_component=bool(kept_largest),
    )


def build_vertex_features(surface: IsoSurface, feature_version: str = "base") -> np.ndarray:
    tau_col = np.full((len(surface.verts), 1), surface.tau, dtype=np.float32)
    features = [surface.verts, surface.normals, tau_col]

    if feature_version == "base":
        return np.concatenate(features, axis=1).astype(np.float32)
    if feature_version not in {"grad", "grad_lap"}:
        raise ValueError(f"Unknown feature_version={feature_version!r}.")
    if surface.abs_grad_rho is None:
        raise ValueError("feature_version requires abs_grad_rho; call attach_density_derivatives first.")

    features.append(surface.abs_grad_rho.reshape(-1, 1).astype(np.float32))
    if feature_version == "grad_lap":
        if surface.laplacian_rho is None:
            raise ValueError("feature_version='grad_lap' requires laplacian_rho.")
        features.append(surface.laplacian_rho.reshape(-1, 1).astype(np.float32))
    return np.concatenate(features, axis=1).astype(np.float32)
