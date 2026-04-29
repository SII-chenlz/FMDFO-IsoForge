from __future__ import annotations

import numpy as np

from src.data.isosurface import (
    attach_density_derivatives,
    build_vertex_features,
    extract_isosurface,
    reconstruct_density_grid,
    select_thresholds_shell_mass_quantile,
)


def test_isosurface_sphere_smoke():
    xs = np.linspace(-1.5, 1.5, 24, dtype=np.float32)
    grid = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1)
    r2 = np.sum(grid**2, axis=-1)
    density = np.exp(-r2).astype(np.float32)
    coords = grid.reshape(-1, 3)
    dens = density.reshape(-1)
    mask = dens > 1e-4
    surface = extract_isosurface(
        coords[mask],
        dens[mask],
        tau=0.3,
        smooth_sigma=0.0,
        min_component_vertices=10,
    )
    x = build_vertex_features(surface)
    assert surface.verts.shape[1] == 3
    assert surface.faces.shape[1] == 3
    assert x.shape == (len(surface.verts), 7)


def test_isosurface_derivative_feature_versions():
    xs = np.linspace(-1.5, 1.5, 24, dtype=np.float32)
    grid_xyz = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1)
    r2 = np.sum(grid_xyz**2, axis=-1)
    density = np.exp(-r2).astype(np.float32)
    coords = grid_xyz.reshape(-1, 3)
    dens = density.reshape(-1)
    mask = dens > 1e-4

    surface = extract_isosurface(
        coords[mask],
        dens[mask],
        tau=0.3,
        smooth_sigma=0.0,
        min_component_vertices=10,
    )
    density_grid = reconstruct_density_grid(coords[mask], dens[mask])
    surface = attach_density_derivatives(surface, density_grid, include_laplacian=True)

    x_base = build_vertex_features(surface)
    x_grad = build_vertex_features(surface, feature_version="grad")
    x_grad_lap = build_vertex_features(surface, feature_version="grad_lap")
    assert x_base.shape == (len(surface.verts), 7)
    assert x_grad.shape == (len(surface.verts), 8)
    assert x_grad_lap.shape == (len(surface.verts), 9)
    assert np.all(np.isfinite(x_grad_lap))
    assert np.all(x_grad[:, -1] >= 0.0)


def test_shell_mass_quantile_thresholds_are_mass_weighted():
    densities = np.array([10.0, 2.0, 1.0], dtype=np.float32)
    thresholds = select_thresholds_shell_mass_quantile(densities, [0.5, 0.9])
    assert thresholds.shape == (2,)
    assert thresholds[0] >= thresholds[1]
    assert thresholds[0] > np.quantile(densities, 0.5)
