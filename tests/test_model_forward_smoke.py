from __future__ import annotations

import torch

from src.models.single_iso_regressor import SingleIsoPoissonRegressor


def test_model_forward_smoke_dense_backend():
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
    x = torch.cat([verts, normals, tau], dim=-1)
    atom_coords = torch.tensor([[0.0, 0.0, -0.4], [0.0, 0.0, 0.6]], dtype=torch.float32)
    atom_types = torch.tensor([8, 1], dtype=torch.long)
    batch = {
        "x": x.unsqueeze(0),
        "verts": verts.unsqueeze(0),
        "faces": faces.unsqueeze(0),
        "atom_coords": atom_coords.unsqueeze(0),
        "atom_types": atom_types.unsqueeze(0),
    }
    model = SingleIsoPoissonRegressor(
        input_dim=7,
        hidden_dim=16,
        num_blocks=1,
        readout_hidden_dim=16,
        mesh_ops_backend="dense",
        config={"inner_prod_features": False, "cmlp_modulate": True, "cmlp_nlayers": 1},
    )
    out = model(batch)
    assert out["pred"].shape == (1,)
    assert out["atom_embeddings"].shape == (1, 2, 16)
    assert torch.isfinite(out["pred"]).all()
