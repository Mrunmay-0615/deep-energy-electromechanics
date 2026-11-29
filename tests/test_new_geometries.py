import math

import numpy as np
import torch

from dem_electromech.config import GeometryConfig, MaterialConfig
from dem_electromech.constitutive.energy import compute_energy_densities
from dem_electromech.constitutive.kinematics import compute_kinematics
from dem_electromech.geometry.mesh import build_mesh
from dem_electromech.models.networks import build_network
from dem_electromech.models.trial_functions import (
    CylindricalTubeTrial,
    PlateWithHoleTrial,
    SemiCylindricalShellTrial,
    SphericalShellTrial,
)
from dem_electromech.problems.analytical import thin_shell_neohookean_stretch
from dem_electromech.problems.registry import (
    build_trial_function,
    default_config,
    evaluate_solution,
)
from dem_electromech.solvers.saddle_point import solve_dem


def test_spherical_shell_octant_volume_exact():
    r_in, r_out = 1.0, 1.5
    geom = GeometryConfig(kind="sphere", rmin=r_in, rmax=r_out, nx=4, ny=6, nz=6, quadrature="gauss3")
    mesh = build_mesh(geom)
    # 1/8 of (4/3)*pi*(r_out^3 - r_in^3)
    expected = (math.pi / 6.0) * (r_out**3 - r_in**3)
    assert math.isclose(mesh.total_volume, expected, rel_tol=1e-6)


def test_plate_with_hole_volume_exact():
    L, R, H = 5.0, 1.5, 0.5
    geom = GeometryConfig(
        kind="plate_with_hole",
        xmin=0.0,
        xmax=L,
        ymin=0.0,
        ymax=L,
        zmin=0.0,
        zmax=H,
        rmin=R,
        rmax=L,
        nx=5,
        ny=8,
        nz=2,
        quadrature="gauss3",
    )
    mesh = build_mesh(geom)
    expected = (L * L - 0.25 * math.pi * R * R) * H
    assert math.isclose(mesh.total_volume, expected, rel_tol=1e-5)


def test_new_trial_functions_dirichlet_bcs():
    # 1. Hollow tube
    g_tube = GeometryConfig(kind="cylinder", rmin=1.0, rmax=1.2, zmin=0.0, zmax=3.0)
    t_tube = CylindricalTubeTrial(g_tube)
    x_tube = torch.tensor([[1.0, 0.0, 0.0], [1.2, 0.0, 1.5]], dtype=torch.float64)
    u, phi = t_tube.apply(x_tube, torch.ones(2, 3, dtype=torch.float64), torch.ones(2, 1, dtype=torch.float64), voltage=2.0)
    assert abs(u[0, 2].item()) < 1e-12
    assert abs(phi[0, 0].item() - 0.0) < 1e-12
    assert abs(phi[1, 0].item() - 2.0) < 1e-12

    # 2. Spherical shell
    g_sph = GeometryConfig(kind="sphere", rmin=1.0, rmax=1.2)
    t_sph = SphericalShellTrial(g_sph)
    x_sph = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.2]], dtype=torch.float64)
    u, phi = t_sph.apply(x_sph, torch.ones(2, 3, dtype=torch.float64), torch.ones(2, 1, dtype=torch.float64), voltage=3.0)
    assert abs(u[0, 0].item()) < 1e-12
    assert abs(u[1, 1].item()) < 1e-12
    assert abs(phi[0, 0].item() - 0.0) < 1e-12
    assert abs(phi[1, 0].item() - 3.0) < 1e-12

    # 3. Plate with hole
    g_ph = GeometryConfig(kind="plate_with_hole", xmin=0.0, xmax=5.0, ymin=0.0, ymax=5.0, zmin=0.0, zmax=0.5, rmin=1.5)
    t_ph = PlateWithHoleTrial(g_ph, end_disp_x=0.5)
    x_ph = torch.tensor([[0.0, 2.0, 0.0], [5.0, 3.0, 0.5]], dtype=torch.float64)
    u, phi = t_ph.apply(x_ph, torch.ones(2, 3, dtype=torch.float64), torch.ones(2, 1, dtype=torch.float64), voltage=1.5)
    assert abs(u[0, 0].item()) < 1e-12
    assert abs(u[0, 2].item()) < 1e-12
    assert abs(u[1, 0].item() - 0.5) < 1e-12
    assert abs(phi[0, 0].item() - 0.0) < 1e-12
    assert abs(phi[1, 0].item() - 1.5) < 1e-12


def test_spherical_shell_matches_thin_shell_analytical():
    cfg = default_config("spherical_shell")
    cfg.geometry.rmin, cfg.geometry.rmax = 1.0, 1.05
    cfg.geometry.nx, cfg.geometry.ny, cfg.geometry.nz = 2, 4, 4
    cfg.material.voltage = 0.025
    cfg.solver.epochs = 30
    cfg.solver.lbfgs_steps = 1200
    res = solve_dem(
        build_network(cfg.network, cfg.geometry),
        build_trial_function(cfg),
        build_mesh(cfg.geometry),
        cfg,
        verbose=False,
    )
    out = evaluate_solution(res.model, build_trial_function(cfg), cfg, nx=4, ny=6, nz=6, compute_stress=False)
    r_ref = np.linalg.norm(out.coords, axis=1)
    r_def = np.linalg.norm(out.deformed, axis=1)
    lam_pred = float((r_def / r_ref).mean())
    lam_true = thin_shell_neohookean_stretch(0.025, 0.05, 1.0, 1.0)
    rel_err = abs(lam_pred - lam_true) / lam_true
    assert rel_err < 0.02, f"Expected <2% error, got {rel_err:.4%}"


def test_semi_cylinder_volume_and_trial_bcs():
    r_in, r_out, h = 19.75, 20.25, 100.0
    geom = GeometryConfig(
        kind="semi_cylinder", rmin=r_in, rmax=r_out, zmin=0.0, zmax=h, nx=2, ny=6, nz=6, quadrature="gauss3"
    )
    mesh = build_mesh(geom)
    expected = 0.25 * math.pi * (r_out**2 - r_in**2) * h
    assert math.isclose(mesh.total_volume, expected, rel_tol=1e-6)

    trial = SemiCylindricalShellTrial(geom)
    x = torch.tensor(
        [[r_in, 0.0, 50.0], [0.0, r_out, 0.0], [0.0, r_out, 50.0]], dtype=torch.float64
    )
    u, phi = trial.apply(x, torch.ones(3, 3, dtype=torch.float64), torch.ones(3, 1, dtype=torch.float64), voltage=4.0)
    # Clamped at Y=0
    assert torch.allclose(u[0], torch.zeros(3, dtype=torch.float64), atol=1e-12)
    # X=0 symmetry (ux=0) and Z=0 symmetry (uz=0)
    assert abs(u[1, 0].item()) < 1e-12 and abs(u[1, 2].item()) < 1e-12
    assert abs(u[2, 0].item()) < 1e-12
    # Voltage BCs at rmin and rmax
    assert abs(phi[0, 0].item() - 0.0) < 1e-12
    assert abs(phi[2, 0].item() - 4.0) < 1e-12


def test_arruda_boyce_energy_reference_and_deformed():
    x = torch.rand(16, 3, dtype=torch.float64, requires_grad=True)
    u0 = 0.0 * x
    kin0 = compute_kinematics(x, u0, phi=None, create_graph=False)
    mat = MaterialConfig(model="arruda_boyce", mu=1e4, kappa=1e7, eps=0.0, n_chains=5.0)
    pm0, _ = compute_energy_densities(kin0, mat)
    assert torch.allclose(pm0, torch.zeros_like(pm0), atol=1e-12)

    u1 = torch.stack([0.1 * x[:, 0], 0.0 * x[:, 1], 0.0 * x[:, 2]], dim=-1)
    kin1 = compute_kinematics(x, u1, phi=None, create_graph=False)
    pm1, _ = compute_energy_densities(kin1, mat)
    assert float(pm1.min().item()) > 0.0
