import math

import pytest
import torch

from dem_electromech.config import GeometryConfig
from dem_electromech.geometry.mesh import build_mesh


@pytest.mark.parametrize("rule", ["gauss2", "gauss3", "trapezoidal", "simpson"])
def test_cuboid_volume_exact(rule: str):
    geom = GeometryConfig(
        kind="cuboid",
        xmin=-1.0,
        xmax=3.0,
        ymin=0.0,
        ymax=2.0,
        zmin=-0.5,
        zmax=1.5,
        nx=3,
        ny=2,
        nz=2,
        quadrature=rule,
    )
    mesh = build_mesh(geom)
    assert math.isclose(mesh.total_volume, 4.0 * 2.0 * 2.0, rel_tol=1e-6)
    assert torch.all(mesh.weights > 0)


def test_gauss2_polynomial_exactness():
    # Integral of x^2 * y^3 + z^2 over [0, 2] x [0, 1] x [0, 3]
    # = (8/3)*(1/4)*3 + (2*1)*(27/3) = 2 + 18 = 20
    geom = GeometryConfig(
        kind="cuboid",
        xmin=0.0,
        xmax=2.0,
        ymin=0.0,
        ymax=1.0,
        zmin=0.0,
        zmax=3.0,
        nx=2,
        ny=2,
        nz=2,
        quadrature="gauss2",
    )
    mesh = build_mesh(geom).to(torch.device("cpu"), torch.float64)
    p = mesh.points
    f = (p[:, 0] ** 2) * (p[:, 1] ** 3) + (p[:, 2] ** 2)
    integral = float(torch.sum(f * mesh.weights).item())
    assert math.isclose(integral, 20.0, rel_tol=1e-12)


def test_cylinder_volume_and_moment_exact():
    R = 3.0
    H = 2.0
    geom = GeometryConfig(
        kind="cylinder",
        rmin=0.0,
        rmax=R,
        zmin=0.0,
        zmax=H,
        nx=4,
        ny=8,
        nz=2,
        quadrature="gauss3",
    )
    mesh = build_mesh(geom).to(torch.device("cpu"), torch.float64)
    expected_vol = math.pi * (R**2) * H
    assert math.isclose(mesh.total_volume, expected_vol, rel_tol=1e-6)

    # Integral of (x^2 + y^2) dV = int r^3 dr dtheta dz = 2*pi * H * R^4 / 4
    r2 = mesh.points[:, 0] ** 2 + mesh.points[:, 1] ** 2
    integral = float(torch.sum(r2 * mesh.weights).item())
    expected_r2 = 0.5 * math.pi * H * (R**4)
    assert math.isclose(integral, expected_r2, rel_tol=1e-6)
