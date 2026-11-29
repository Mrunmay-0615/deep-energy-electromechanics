import numpy as np

from dem_electromech.geometry.mesh import build_mesh
from dem_electromech.models.networks import build_network
from dem_electromech.problems.analytical import gent_cube_stretch, neohookean_slab_stretch
from dem_electromech.problems.registry import (
    build_trial_function,
    default_config,
    evaluate_solution,
)
from dem_electromech.solvers.saddle_point import solve_dem


def test_uniform_cube_matches_gent_analytical():
    cfg = default_config("uniform_cube")
    cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 3
    cfg.material.voltage = 0.6
    cfg.material.im = 4.0
    cfg.solver.epochs = 150
    cfg.solver.lbfgs_steps = 40

    mesh = build_mesh(cfg.geometry)
    model = build_network(cfg.network, cfg.geometry)
    trial = build_trial_function(cfg)
    res = solve_dem(model, trial, mesh, cfg, verbose=False)
    out = evaluate_solution(res.model, trial, cfg, nx=6, ny=6, nz=6)

    # Lateral stretch lambda = 1 + u_x(xmax) / L
    top_x = out.coords[:, 0] == cfg.geometry.xmax
    lam_pred = float(1.0 + out.u[top_x, 0].mean() / cfg.geometry.lx)
    lam_true = gent_cube_stretch(
        cfg.material.voltage, cfg.geometry.lz, cfg.material.mu, cfg.material.eps, cfg.material.im
    )
    rel_err = abs(lam_pred - lam_true) / lam_true
    assert rel_err < 0.02, f"Expected <2% error, got {rel_err:.4%} (pred={lam_pred:.4f}, true={lam_true:.4f})"


def test_pull_in_slab_matches_joglekar_analytical():
    cfg = default_config("pull_in_instability")
    cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 3
    cfg.material.voltage = 15.0
    cfg.solver.epochs = 150
    cfg.solver.lbfgs_steps = 40

    mesh = build_mesh(cfg.geometry)
    model = build_network(cfg.network, cfg.geometry)
    trial = build_trial_function(cfg)
    res = solve_dem(model, trial, mesh, cfg, verbose=False)
    out = evaluate_solution(res.model, trial, cfg, nx=6, ny=6, nz=6)

    top_z = out.coords[:, 2] == cfg.geometry.zmax
    lam_z_pred = float(1.0 + out.u[top_z, 2].mean() / cfg.geometry.lz)
    lam_z_true = neohookean_slab_stretch(
        cfg.material.voltage, cfg.geometry.lz, cfg.material.mu, cfg.material.eps
    )
    rel_err = abs(lam_z_pred - lam_z_true) / lam_z_true
    assert rel_err < 0.02, f"Expected <2% error, got {rel_err:.4%} (pred={lam_z_pred:.4f}, true={lam_z_true:.4f})"


def test_circular_membrane_runs_cleanly():
    cfg = default_config("circular_membrane")
    cfg.geometry.nx = 4
    cfg.geometry.ny = 6
    cfg.geometry.nz = 2
    cfg.solver.epochs = 80
    cfg.solver.lbfgs_steps = 20

    mesh = build_mesh(cfg.geometry)
    model = build_network(cfg.network, cfg.geometry)
    trial = build_trial_function(cfg)
    res = solve_dem(model, trial, mesh, cfg, verbose=False)
    out = evaluate_solution(res.model, trial, cfg, nx=6, ny=8, nz=3)

    assert np.all(np.isfinite(out.u))
    assert np.all(np.isfinite(out.phi))
    assert np.all(np.isfinite(out.von_mises))
    # Downward gravity body force -> center deflects downward (uz < 0)
    center = np.hypot(out.coords[:, 0], out.coords[:, 1]) < 1e-6
    assert out.u[center, 2].mean() < 0.0
