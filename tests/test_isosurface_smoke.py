from __future__ import annotations

import numpy as np

from src.data.isosurface import build_vertex_features, extract_single_isosurface


def test_isosurface_sphere_smoke():
    xs = np.linspace(-1.5, 1.5, 24, dtype=np.float32)
    grid = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1)
    r2 = np.sum(grid**2, axis=-1)
    density = np.exp(-r2).astype(np.float32)
    coords = grid.reshape(-1, 3)
    dens = density.reshape(-1)
    mask = dens > 1e-4
    surface = extract_single_isosurface(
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
