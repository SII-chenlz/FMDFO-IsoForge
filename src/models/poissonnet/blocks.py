from __future__ import annotations

import torch
import torch.nn as nn

from .common import (
    PoissonBlockMLP,
    PoissonSolver,
    faces_to_vertices,
    vertices_to_faces,
)


class ComplexRotationScale(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.modulator = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, 2 * out_dim),
        )
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, real: torch.Tensor, imag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phase, scale = self.modulator(x).chunk(2, dim=-1)
        scale = self.softplus(scale) + 1e-8
        cos = torch.cos(phase)
        sin = torch.sin(phase)
        out_real = (real * cos - imag * sin) * scale
        out_imag = (real * sin + imag * cos) * scale
        return out_real, out_imag


class ComplexLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, nonlin: bool = True):
        super().__init__()
        self.real = nn.Linear(in_dim, out_dim, bias=False)
        self.imag = nn.Linear(in_dim, out_dim, bias=False)
        self.nonlin = nonlin
        if nonlin:
            self.mag_bias = nn.Parameter(torch.zeros(out_dim))
            self.act = nn.GELU()

    def forward(self, real: torch.Tensor, imag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_real = self.real(real) - self.imag(imag)
        y_imag = self.real(imag) + self.imag(real)
        if self.nonlin:
            radius = torch.sqrt(y_real.pow(2) + y_imag.pow(2) + 1e-8)
            scale = self.act(radius + self.mag_bias) / (radius + 1e-8)
            y_real = y_real * scale
            y_imag = y_imag * scale
        return y_real, y_imag


class ComplexMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, num_layers: int = 2, modulate: bool = True):
        super().__init__()
        layers = []
        for i in range(max(num_layers - 1, 0)):
            layers.append(ComplexLayer(in_dim if i == 0 else hidden_dim, hidden_dim, nonlin=True))
        layers.append(ComplexLayer(hidden_dim if num_layers > 1 else in_dim, out_dim, nonlin=False))
        self.layers = nn.ModuleList(layers)
        self.out_dim = out_dim
        self.modulator = ComplexRotationScale(in_dim, in_dim) if modulate else None

    def forward(self, f: torch.Tensor, x_face: torch.Tensor | None = None) -> torch.Tensor:
        real = f[:, 0::2, :]
        imag = f[:, 1::2, :]
        if self.modulator is not None:
            if x_face is None:
                raise ValueError("x_face is required when gradient modulation is enabled.")
            real, imag = self.modulator(x_face, real, imag)
        for layer in self.layers:
            real, imag = layer(real, imag)
        out = torch.empty(f.shape[0], real.shape[1] * 2, self.out_dim, device=f.device, dtype=f.dtype)
        out[:, 0::2, :] = real
        out[:, 1::2, :] = imag
        return out


class PoissonBlock(nn.Module):
    def __init__(self, hidden_dim: int, config: dict):
        super().__init__()
        self.mass_norm = bool(config.get("mass_norm", False))
        self.inner_prod_features = bool(config.get("inner_prod_features", False))
        self.grad_mlp = ComplexMLP(
            in_dim=hidden_dim,
            out_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=int(config.get("cmlp_nlayers", 2)),
            modulate=bool(config.get("cmlp_modulate", True)),
        )
        mlp_in = hidden_dim + hidden_dim
        if self.inner_prod_features:
            self.grad_features = ComplexLayer(hidden_dim, hidden_dim, nonlin=False)
            self.grad_scaler = nn.Parameter(1e-2 * torch.ones(hidden_dim))
            mlp_in += hidden_dim
        self.vert_mlp = PoissonBlockMLP(
            in_dim=mlp_in,
            out_dim=hidden_dim,
            hidden_dim=hidden_dim,
            drop=float(config.get("dropout", config.get("dropout_p", 0.0))),
            drop_path=float(config.get("drop_path", 0.0)),
            norm=bool(config.get("mlp_norm", False)),
            grad_inputs=self.inner_prod_features,
        )

    def forward(
        self,
        x: torch.Tensor,
        M: torch.Tensor,
        G: torch.Tensor,
        solvers: list[object],
        faces: torch.Tensor,
        vertex_mass: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_vertices, _ = x.shape
        grads_in = torch.bmm(G, x)
        x_face = vertices_to_faces(x, faces)
        grads = self.grad_mlp(grads_in, x_face)
        rhs = torch.bmm(G.transpose(1, 2), M.unsqueeze(-1) * grads)

        u = torch.empty_like(rhs)
        for b in range(batch_size):
            if rhs.shape[-1] > 128:
                for start in range(0, rhs.shape[-1], 128):
                    u[b, :, start : start + 128] = PoissonSolver.apply(
                        solvers[b], rhs[b, :, start : start + 128].contiguous()
                    )
            else:
                u[b] = PoissonSolver.apply(solvers[b], rhs[b].contiguous())

        mean = (u * vertex_mass.unsqueeze(-1)).sum(dim=1, keepdim=True)
        mean = mean / vertex_mass.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
        u = u - mean

        gradient_features = None
        if self.inner_prod_features:
            gin_x, gin_y = grads_in[:, 0::2, :], grads_in[:, 1::2, :]
            g_x, g_y = grads[:, 0::2, :], grads[:, 1::2, :]
            g_x, g_y = self.grad_features(g_x, g_y)
            inner = g_x * gin_x + g_y * gin_y
            face_areas = M[:, 0::2]
            gradient_features = faces_to_vertices(inner, faces, face_areas, num_vertices=num_vertices)
            gradient_features = torch.tanh(gradient_features * self.grad_scaler)

        return self.vert_mlp(
            x,
            u,
            gradient_features,
            mass=vertex_mass if self.mass_norm else None,
        )
