from __future__ import annotations

import torch
import torch.nn as nn


class PoissonSolver(torch.autograd.Function):
    @staticmethod
    def forward(ctx, solver, rhs: torch.Tensor):
        ctx.solver = solver
        out = torch.zeros_like(rhs)
        solver.solve(rhs.contiguous(), out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        grad_rhs = None
        if ctx.needs_input_grad[1]:
            grad_rhs = torch.zeros_like(grad_output)
            ctx.solver.solve(grad_output.contiguous(), grad_rhs)
        del ctx.solver
        return None, grad_rhs


class Mlp(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PoissonNetNorm(nn.Module):
    def __init__(self, mode: str, hidden_size: int, eps: float = 1e-12):
        super().__init__()
        if mode not in {"vertex", "function"}:
            raise ValueError(f"Unknown norm mode: {mode}")
        self.mode = mode
        self.dim = -1 if mode == "vertex" else -2
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, mass: torch.Tensor | None = None) -> torch.Tensor:
        if mass is not None and self.mode == "function":
            mass_sum = mass.sum(dim=1, keepdim=True).clamp_min(1e-12)
            mass_e = mass.unsqueeze(-1)
            mean = (mass_e * x).sum(dim=1, keepdim=True) / mass_sum.unsqueeze(-1)
            var = (mass_e * (x - mean).pow(2)).sum(dim=1, keepdim=True) / mass_sum.unsqueeze(-1)
        else:
            mean = x.mean(dim=self.dim, keepdim=True)
            var = (x - mean).pow(2).mean(dim=self.dim, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, 1, -1) + self.bias.view(1, 1, -1)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(x.new_full(shape, keep_prob))
        return x * mask / keep_prob


class PoissonBlockMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        drop: float = 0.0,
        drop_path: float = 0.0,
        norm: bool = False,
        grad_inputs: bool = False,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.norm_pde = (PoissonNetNorm("function", in_dim // 3 if grad_inputs else in_dim // 2) if norm else None)
        self.norm_grad = (PoissonNetNorm("function", in_dim // 3) if norm and grad_inputs else None)
        self.mlp1 = Mlp(in_dim + extra_dim, hidden_dim, hidden_dim, drop=drop)
        self.mlp2 = Mlp(hidden_dim, out_dim, hidden_dim, drop=drop)
        self.ls1 = nn.Parameter(torch.ones(out_dim))
        self.ls2 = nn.Parameter(torch.ones(out_dim))
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        pde_sol: torch.Tensor,
        grad_features: torch.Tensor | None = None,
        extra_features: torch.Tensor | None = None,
        mass: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.norm_pde is not None:
            pde_sol = self.norm_pde(pde_sol, mass)
        parts = [x, pde_sol]
        if extra_features is not None:
            parts.append(extra_features)
        if grad_features is not None:
            if self.norm_grad is not None:
                grad_features = self.norm_grad(grad_features, mass)
            parts.append(grad_features)
        residual = self.drop_path1(self.ls1 * self.mlp1(torch.cat(parts, dim=-1)))
        out = x + residual
        residual = self.drop_path2(self.ls2 * self.mlp2(out))
        return out + residual


def vertices_to_faces(x: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    gather_x = x.unsqueeze(-1).expand(-1, -1, -1, 3)
    gather_faces = faces.unsqueeze(2).expand(-1, -1, x.shape[-1], -1)
    return torch.gather(gather_x, 1, gather_faces).mean(dim=-1)


def faces_to_vertices(
    face_data: torch.Tensor,
    faces: torch.Tensor,
    face_areas: torch.Tensor,
    num_vertices: int,
) -> torch.Tensor:
    batch_size, num_faces, channels = face_data.shape
    expanded = face_data.unsqueeze(2).expand(batch_size, num_faces, 3, channels)
    flat_data = expanded.reshape(batch_size, num_faces * 3, channels)
    flat_faces = faces.reshape(batch_size, num_faces * 3)
    weights = (face_areas.unsqueeze(-1) / 3.0).expand(batch_size, num_faces, 3)
    flat_weights = weights.reshape(batch_size, num_faces * 3)
    out = torch.zeros(batch_size, num_vertices, channels, device=face_data.device, dtype=face_data.dtype)
    mass = torch.zeros(batch_size, num_vertices, device=face_data.device, dtype=face_data.dtype)
    out.scatter_add_(1, flat_faces.unsqueeze(-1).expand_as(flat_data), flat_data * flat_weights.unsqueeze(-1))
    mass.scatter_add_(1, flat_faces, flat_weights)
    return out / mass.clamp_min(1e-12).unsqueeze(-1)


def area_weighted_mean(x: torch.Tensor, vertex_mass: torch.Tensor) -> torch.Tensor:
    return (x * vertex_mass.unsqueeze(-1)).sum(dim=1) / vertex_mass.sum(dim=1, keepdim=True).clamp_min(1e-12)
