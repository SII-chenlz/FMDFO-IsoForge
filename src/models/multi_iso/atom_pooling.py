from __future__ import annotations

import torch


def atom_centered_surface_pool(
    vertex_features: torch.Tensor,
    verts: torch.Tensor,
    vertex_mass: torch.Tensor,
    atom_coords: torch.Tensor,
    sigma: float = 1.5,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    if vertex_features.ndim != 2:
        raise ValueError(f"vertex_features must have shape (N, H), got {vertex_features.shape}.")
    if verts.ndim != 2 or verts.shape[-1] != 3:
        raise ValueError(f"verts must have shape (N, 3), got {verts.shape}.")
    if atom_coords.ndim != 2 or atom_coords.shape[-1] != 3:
        raise ValueError(f"atom_coords must have shape (A, 3), got {atom_coords.shape}.")
    if verts.shape[0] != vertex_features.shape[0]:
        raise ValueError("verts and vertex_features must have the same vertex count.")

    mass = vertex_mass.reshape(-1).to(device=vertex_features.device, dtype=vertex_features.dtype)
    if mass.shape[0] != vertex_features.shape[0]:
        raise ValueError("vertex_mass and vertex_features must have the same vertex count.")

    atom_coords = atom_coords.to(device=vertex_features.device, dtype=vertex_features.dtype)
    verts = verts.to(device=vertex_features.device, dtype=vertex_features.dtype)
    sigma_t = vertex_features.new_tensor(float(sigma)).clamp_min(eps)
    dist2 = torch.cdist(atom_coords, verts).square()
    weights = torch.exp(-0.5 * dist2 / sigma_t.square()) * mass.clamp_min(0.0).unsqueeze(0)
    denom = weights.sum(dim=-1, keepdim=True).clamp_min(eps)
    atom_features = weights @ vertex_features / denom
    return atom_features, denom.squeeze(-1)


def atom_mean_pool(atom_features: torch.Tensor) -> torch.Tensor:
    if atom_features.ndim != 2:
        raise ValueError(f"atom_features must have shape (A, H), got {atom_features.shape}.")
    if atom_features.shape[0] == 0:
        raise ValueError("atom_features must contain at least one atom.")
    return atom_features.mean(dim=0)
