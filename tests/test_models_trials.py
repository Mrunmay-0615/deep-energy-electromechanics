import pytest
import torch

from dem_electromech.config import GeometryConfig, NetworkConfig
from dem_electromech.models.networks import build_network
from dem_electromech.models.trial_functions import (
    BilayerCantileverTrial,
    CircularMembraneTrial,
    SymmetryPlanesTrial,
)


@pytest.mark.parametrize("arch", ["dual", "shared"])
@pytest.mark.parametrize("fourier", [False, True])
def test_network_forward_and_param_groups(arch: str, fourier: bool):
    geom = GeometryConfig(xmin=-2.0, xmax=2.0, ymin=-1.0, ymax=1.0, zmin=0.0, zmax=1.0)
    net_cfg = NetworkConfig(
        architecture=arch,
        u_hidden_dims=[16, 16],
        phi_hidden_dims=[12],
        use_fourier_features=fourier,
        fourier_dim=8,
        param_dim=1,
    )
    model = build_network(net_cfg, geom)
    x = torch.randn(10, 3)
    p = torch.rand(10, 1)
    u_raw, phi_raw = model(x, params=p)
    assert u_raw.shape == (10, 3)
    assert phi_raw.shape == (10, 1)
    assert len(list(model.u_parameters())) > 0
    assert len(list(model.phi_parameters())) > 0


def test_symmetry_planes_trial_dirichlet_bcs():
    geom = GeometryConfig(xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0, zmin=0.0, zmax=1.0)
    trial = SymmetryPlanesTrial(geom, symmetric_voltage=False)
    V = 2.5

    # Points on x=0, y=0, z=0, z=1 faces
    x = torch.tensor(
        [
            [0.0, 0.4, 0.7],
            [0.3, 0.0, 0.8],
            [0.5, 0.6, 0.0],
            [0.2, 0.9, 1.0],
        ],
        dtype=torch.float64,
    )
    u_raw = torch.ones(4, 3, dtype=torch.float64) * 3.14
    phi_raw = torch.ones(4, 1, dtype=torch.float64) * -2.71
    u, phi = trial.apply(x, u_raw, phi_raw, voltage=V)

    assert abs(u[0, 0].item()) < 1e-12
    assert abs(u[1, 1].item()) < 1e-12
    assert abs(u[2, 2].item()) < 1e-12
    assert abs(phi[2, 0].item() - 0.0) < 1e-12
    assert abs(phi[3, 0].item() - V) < 1e-12


def test_bilayer_cantilever_dirichlet_bcs():
    geom = GeometryConfig(xmin=0.0, xmax=20.0, ymin=-2.0, ymax=2.0, zmin=-0.5, zmax=0.5)
    trial = BilayerCantileverTrial(geom)
    V = 3.2
    x = torch.tensor(
        [
            [0.0, 1.0, 0.25],   # clamped face x=0
            [10.0, 0.0, 0.0],   # grounded midplane z=0
            [15.0, -1.0, 0.5],  # top electrode z=0.5
        ],
        dtype=torch.float64,
    )
    u_raw = torch.ones(3, 3, dtype=torch.float64) * 5.0
    phi_raw = torch.ones(3, 1, dtype=torch.float64) * 7.0
    u, phi = trial.apply(x, u_raw, phi_raw, voltage=V)

    assert torch.allclose(u[0], torch.zeros(3, dtype=torch.float64), atol=1e-12)
    assert abs(phi[1, 0].item() - 0.0) < 1e-12
    assert abs(phi[2, 0].item() - V) < 1e-12


def test_circular_membrane_dirichlet_bcs():
    R = 10.0
    geom = GeometryConfig(kind="cylinder", rmin=0.0, rmax=R, zmin=0.0, zmax=1.0)
    trial = CircularMembraneTrial(geom)
    V = 4.0
    x = torch.tensor(
        [
            [R, 0.0, 0.5],      # outer rim
            [0.0, -R, 0.2],     # outer rim
            [3.0, 4.0, 0.0],    # bottom electrode z=0
            [3.0, 4.0, 1.0],    # top electrode z=1
        ],
        dtype=torch.float64,
    )
    u_raw = torch.ones(4, 3, dtype=torch.float64) * 2.0
    phi_raw = torch.ones(4, 1, dtype=torch.float64) * -3.0
    u, phi = trial.apply(x, u_raw, phi_raw, voltage=V)

    assert torch.allclose(u[0], torch.zeros(3, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(u[1], torch.zeros(3, dtype=torch.float64), atol=1e-12)
    assert abs(phi[2, 0].item() - 0.0) < 1e-12
    assert abs(phi[3, 0].item() - V) < 1e-12
