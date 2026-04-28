from __future__ import annotations

from dataclasses import dataclass

import torch


class DensePoissonSolver:
    def __init__(self, matrix: torch.Tensor):
        self.matrix = matrix

    def solve(self, rhs: torch.Tensor, out: torch.Tensor) -> None:
        sol = torch.linalg.solve(self.matrix.to(rhs.device, rhs.dtype), rhs)
        out.copy_(sol)


@dataclass
class MeshOperators:
    vertex_mass: torch.Tensor
    solvers: list[object]
    G: torch.Tensor
    M: torch.Tensor


def _construct_with_torch_mesh_ops(
    verts: torch.Tensor,
    faces: torch.Tensor,
    high_precision: bool = False,
) -> MeshOperators:
    import cholespy
    import torch_mesh_ops as tmo

    verts = verts.contiguous()
    faces = faces.contiguous()
    if verts.ndim == 2:
        verts = verts.unsqueeze(0)
        faces = faces.unsqueeze(0)
    if high_precision:
        verts = verts.double()

    batch_size, num_verts, _ = verts.shape
    device = verts.device
    vertex_mass = tmo.vertex_mass_batched(verts, faces, 1e-8).float()
    face_areas = tmo.face_areas_batched(verts, faces).float()
    edge_lengths = tmo.edge_lengths_batched(verts, faces)
    G = tmo.intrinsic_gradient_batched(edge_lengths, faces).float()
    M = torch.repeat_interleave(face_areas, 2, dim=-1)
    laps = tmo.cotangent_laplacian_batched(verts, faces, 1e-10).float()

    solvers = []
    for b in range(batch_size):
        L = laps[b]
        eps = 1e-6
        for _ in range(5):
            try:
                diag = torch.sparse.spdiags(
                    eps * torch.ones(num_verts, device=device),
                    torch.zeros(1, dtype=torch.long, device=device),
                    (num_verts, num_verts),
                )
                L_reg = L + diag
                solvers.append(
                    cholespy.CholeskySolverF(
                        n_rows=L_reg.shape[-1],
                        ii=L_reg._indices()[0],
                        jj=L_reg._indices()[1],
                        x=L_reg._values(),
                        type=cholespy.MatrixType.COO,
                    )
                )
                break
            except Exception:
                eps *= 10.0
        else:
            raise RuntimeError(f"Failed to factorize Laplacian for mesh {b}.")
    return MeshOperators(vertex_mass=vertex_mass, solvers=solvers, G=G, M=M)


def _dense_single_mesh_ops(verts: torch.Tensor, faces: torch.Tensor) -> MeshOperators:
    device = verts.device
    dtype = verts.dtype
    num_verts = verts.shape[0]
    num_faces = faces.shape[0]
    G = torch.zeros((2 * num_faces, num_verts), dtype=dtype, device=device)
    face_areas = torch.zeros(num_faces, dtype=dtype, device=device)
    vertex_mass = torch.zeros(num_verts, dtype=dtype, device=device)

    for f_idx in range(num_faces):
        i, j, k = faces[f_idx].tolist()
        p0, p1, p2 = verts[i], verts[j], verts[k]
        e1 = p1 - p0
        e2 = p2 - p0
        x1 = torch.linalg.norm(e1).clamp_min(1e-12)
        x2 = torch.dot(e2, e1) / x1
        y2_sq = torch.dot(e2, e2) - x2 * x2
        y2 = torch.sqrt(y2_sq.clamp_min(1e-12))
        area = 0.5 * torch.linalg.norm(torch.cross(e1, e2, dim=0)).clamp_min(1e-12)
        face_areas[f_idx] = area
        vertex_mass[[i, j, k]] += area / 3.0

        grad1 = torch.stack([1.0 / x1, -x2 / (x1 * y2)])
        grad2 = torch.stack([torch.zeros((), dtype=dtype, device=device), 1.0 / y2])
        grad0 = -grad1 - grad2
        G[2 * f_idx : 2 * f_idx + 2, i] = grad0
        G[2 * f_idx : 2 * f_idx + 2, j] = grad1
        G[2 * f_idx : 2 * f_idx + 2, k] = grad2

    M = torch.repeat_interleave(face_areas, 2)
    stiffness = G.transpose(0, 1) @ (M.unsqueeze(-1) * G)
    stiffness = stiffness + 1e-6 * torch.eye(num_verts, dtype=dtype, device=device)
    return MeshOperators(
        vertex_mass=vertex_mass.unsqueeze(0),
        solvers=[DensePoissonSolver(stiffness)],
        G=G.unsqueeze(0),
        M=M.unsqueeze(0),
    )


@torch.no_grad()
def construct_mesh_operators(
    verts: torch.Tensor,
    faces: torch.Tensor,
    backend: str = "auto",
    high_precision: bool = False,
) -> MeshOperators:
    if verts.ndim == 3 and verts.shape[0] != 1 and backend == "dense":
        raise ValueError("Dense fallback only supports batch_size=1.")

    if backend in {"auto", "torch_mesh_ops"}:
        try:
            return _construct_with_torch_mesh_ops(verts, faces, high_precision=high_precision)
        except Exception:
            if backend == "torch_mesh_ops":
                raise

    if verts.ndim == 3:
        verts_0 = verts[0]
        faces_0 = faces[0]
    else:
        verts_0 = verts
        faces_0 = faces
    return _dense_single_mesh_ops(verts_0, faces_0)
