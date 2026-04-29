from __future__ import annotations

import torch

from src.data.mesh_ops import construct_mesh_operators
from src.models.poissonnet import PoissonMeshEncoder


def test_poissonnet_encoder_forward_dense_backend():
    verts = torch.tensor(
        [
            [1.0, 0.0, -0.5],
            [-1.0, 0.0, -0.5],
            [0.0, 1.0, 0.5],
            [0.0, -1.0, 0.5],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 2, 3], [1, 3, 2], [0, 1, 2], [0, 3, 1]], dtype=torch.long)
    normals = torch.nn.functional.normalize(verts, dim=-1)
    tau = torch.full((verts.shape[0], 1), 0.05)
    grad = torch.full((verts.shape[0], 1), 0.7)
    x = torch.cat([verts, normals, tau, grad], dim=-1).unsqueeze(0)
    verts_b = verts.unsqueeze(0)
    faces_b = faces.unsqueeze(0)

    ops = construct_mesh_operators(verts_b, faces_b, backend="dense", high_precision=True)
    encoder = PoissonMeshEncoder(
        input_dim=8,
        hidden_dim=16,
        num_blocks=1,
        config={"inner_prod_features": False, "cmlp_modulate": True, "cmlp_nlayers": 1},
    )
    out = encoder(
        x=x,
        M=ops.M,
        G=ops.G,
        solvers=ops.solvers,
        faces=faces_b,
        vertex_mass=ops.vertex_mass,
    )
    assert out["vertex_features"].shape == (1, 4, 16)
    assert out["embedding"].shape == (1, 16)
    assert torch.isfinite(out["embedding"]).all()
