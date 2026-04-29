from __future__ import annotations

import torch


def component_weighted_pool(
    component_embeddings: list[torch.Tensor],
    component_weights: list[torch.Tensor],
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not component_embeddings:
        raise ValueError("component_embeddings must be non-empty.")
    embeddings = torch.stack(component_embeddings, dim=0)
    weights = torch.stack([w.reshape(()) for w in component_weights], dim=0).to(
        device=embeddings.device,
        dtype=embeddings.dtype,
    )
    weights = weights.clamp_min(0.0)
    denom = weights.sum().clamp_min(eps)
    norm_weights = weights / denom
    pooled = (norm_weights.unsqueeze(-1) * embeddings).sum(dim=0)
    return pooled, norm_weights
