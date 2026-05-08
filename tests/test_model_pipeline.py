from __future__ import annotations

import torch

from src.data.mesh_ops import construct_mesh_operator_cache, construct_mesh_operators
from src.models.multi_iso_dynamics import MultiIsoDynamicsRegressor, compute_state_weights
from src.models.poissonnet import PoissonMeshEncoder
from src.training import dynamics_consistency_loss


def _tetra_mesh(scale: float = 1.0, shift: float = 0.0):
    verts = scale * torch.tensor(
        [
            [1.0, 0.0, -0.5],
            [-1.0, 0.0, -0.5],
            [0.0, 1.0, 0.5],
            [0.0, -1.0, 0.5],
        ],
        dtype=torch.float32,
    )
    verts[:, 0] += shift
    faces = torch.tensor([[0, 2, 3], [1, 3, 2], [0, 1, 2], [0, 3, 1]], dtype=torch.long)
    return verts, faces


def _tetra_component(tau: float, shift: float = 0.0, scale: float = 1.0) -> dict:
    verts, faces = _tetra_mesh(scale=scale, shift=shift)
    normals = torch.nn.functional.normalize(verts, dim=-1)
    tau_col = torch.full((verts.shape[0], 1), tau, dtype=torch.float32)
    grad_col = torch.full((verts.shape[0], 1), 0.5 + tau, dtype=torch.float32)
    x = torch.cat([verts, normals, tau_col, grad_col], dim=-1)
    return {
        "component_id": 0,
        "verts": verts,
        "faces": faces,
        "normals": normals,
        "x": x,
        "surface_area": torch.tensor(1.0 + scale, dtype=torch.float32),
        "enclosed_volume": torch.tensor(scale**3, dtype=torch.float32),
        "mean_abs_grad_rho": torch.tensor(0.5 + tau, dtype=torch.float32),
    }


def _with_cached_ops(component: dict) -> dict:
    component = dict(component)
    component["mesh_ops"] = construct_mesh_operator_cache(
        component["verts"],
        component["faces"],
        backend="dense",
        high_precision=True,
    )
    return component


def _layer(layer_id: int, tau: float, scale: float, num_components: int = 1) -> dict:
    components = [
        _with_cached_ops(_tetra_component(tau=tau, shift=1.5 * component_id, scale=scale + 0.1 * component_id))
        for component_id in range(num_components)
    ]
    return {
        "layer_id": layer_id,
        "tau": torch.tensor(tau, dtype=torch.float32),
        "surface_area": torch.tensor(sum(float(c["surface_area"]) for c in components), dtype=torch.float32),
        "enclosed_volume": torch.tensor(scale**3, dtype=torch.float32),
        "mean_abs_grad_rho": torch.tensor(0.5 + tau, dtype=torch.float32),
        "components": components,
    }


def _component_vertex_mass_sum(component: dict) -> torch.Tensor:
    return component["mesh_ops"]["vertex_mass"].sum()


def test_poissonnet_encoder_forward_dense_backend():
    verts, faces = _tetra_mesh()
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


def test_electron_mass_state_weights_include_tau_factor():
    layers = [
        {"tau": torch.tensor(0.50), "surface_area": torch.tensor(1.0), "mean_abs_grad_rho": torch.tensor(1.0)},
        {"tau": torch.tensor(0.25), "surface_area": torch.tensor(1.0), "mean_abs_grad_rho": torch.tensor(1.0)},
    ]
    electron_weights, _ = compute_state_weights(layers, weight_mode="electron_mass")
    volume_weights, _ = compute_state_weights(layers, weight_mode="coarea_volume")
    assert torch.allclose(electron_weights, torch.tensor([2.0 / 3.0, 1.0 / 3.0]))
    assert torch.allclose(volume_weights, torch.tensor([0.5, 0.5]))


def test_component_area_weighted_forward_without_atom_coords_variable_components():
    batch = {
        "mol_id": ["synthetic"],
        "layers": [
            _layer(0, tau=0.50, scale=0.9, num_components=1),
            _layer(1, tau=0.25, scale=1.1, num_components=2),
            _layer(2, tau=0.10, scale=1.3, num_components=3),
        ],
        "target": torch.tensor([-1.0], dtype=torch.float32),
        "target_norm": torch.tensor([0.0], dtype=torch.float32),
    }
    model = MultiIsoDynamicsRegressor(
        input_dim=8,
        hidden_dim=16,
        num_blocks=1,
        num_dynamics_bases=4,
        control_hidden_dim=16,
        aggregation_dim=12,
        readout_hidden_dim=16,
        mesh_ops_backend="dense",
        config={
            "inner_prod_features": False,
            "cmlp_modulate": True,
            "cmlp_nlayers": 1,
            "weight_mode": "electron_mass",
            "pooling_type": "component_area_weighted",
        },
    )
    out = model(batch)
    dyn_loss = dynamics_consistency_loss(out["dynamics_pred"], out["dynamics_target"])

    assert out["pred"].shape == (1,)
    assert out["embedding"].shape == (1, 24)
    assert out["h_layers"].shape == (3, 16)
    assert out["s_layers"].shape == (3, 16)
    assert out["controls"].shape == (2, 4)
    assert out["dynamics_pred"].shape == (2, 16)
    assert out["dynamics_target"].shape == (2, 16)
    assert out["debug"]["num_components_per_layer"] == [1, 2, 3]
    assert out["debug"]["layer_embeddings"].shape == (3, 16)
    assert out["debug"]["h_layers_raw"].shape == (3, 16)
    assert out["debug"]["s_layers"].shape == (3, 16)
    assert out["debug"]["layer_electron_masses"].shape == (3,)
    assert out["debug"]["component_tokens"][0].shape == (1, 16)
    assert out["debug"]["component_tokens"][1].shape == (2, 16)
    assert out["debug"]["component_tokens"][2].shape == (3, 16)
    assert out["debug"]["component_centers"][0].shape == (1, 3)
    assert out["debug"]["component_centers"][1].shape == (2, 3)
    assert out["debug"]["component_centers"][2].shape == (3, 3)
    for weights in out["debug"]["component_attention_weights"]:
        assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)
    expected_area_weights = []
    for layer in batch["layers"]:
        masses = torch.stack([_component_vertex_mass_sum(component) for component in layer["components"]], dim=0)
        expected_area_weights.append(masses / masses.sum())
    for got, exp in zip(out["debug"]["component_attention_weights"], expected_area_weights):
        assert torch.allclose(got, exp, atol=1e-6)
    assert torch.isfinite(out["pred"]).all()
    assert torch.isfinite(dyn_loss).all()
    assert torch.allclose(out["state_weights"].sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(out["control_weights"].sum(), torch.tensor(1.0), atol=1e-6)
    expected_state_weights = out["debug"]["layer_electron_masses"] / out["debug"]["layer_electron_masses"].sum()
    assert torch.allclose(out["state_weights"], expected_state_weights, atol=1e-6)
