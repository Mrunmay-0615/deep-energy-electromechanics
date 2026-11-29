from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from dem_electromech.geometry.mesh import build_mesh
from dem_electromech.models.networks import build_network
from dem_electromech.problems.analytical import (
    gent_cube_stretch,
    gent_cube_voltage,
    neohookean_pull_in_critical,
    neohookean_slab_stretch,
    neohookean_slab_voltage,
)
from dem_electromech.problems.registry import (
    build_trial_function,
    default_config,
    evaluate_solution,
)
from dem_electromech.solvers.parametric import (
    predict_parametric_stretch,
    train_parametric_dem,
)
from dem_electromech.solvers.saddle_point import solve_dem
from dem_electromech.visualization.plots import (
    plot_ablation_bar,
    plot_deformed_3d,
    plot_energy_convergence,
    plot_voltage_stretch_curve,
)

ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _lateral_stretch_cube(cfg, eval_out) -> float:
    top_x = np.isclose(eval_out.coords[:, 0], cfg.geometry.xmax)
    return float(1.0 + eval_out.u[top_x, 0].mean() / cfg.geometry.lx)


def _thickness_stretch_slab(cfg, eval_out) -> float:
    top_z = np.isclose(eval_out.coords[:, 2], cfg.geometry.zmax)
    return float(1.0 + eval_out.u[top_z, 2].mean() / cfg.geometry.lz)


def run_uniform_cube_validation() -> dict:
    print("\n=== 1. Uniform DE Cube (Report Section 4.1: Gent Model, Im = 3, 4, 5) ===")
    curves = []
    colors = {3.0: "#2563eb", 4.0: "#dc2626", 5.0: "#059669"}
    summary: dict[str, dict] = {}
    voltages = np.round(np.arange(0.1, 1.05, 0.1), 2)

    for im in (3.0, 4.0, 5.0):
        lam_max = gent_cube_stretch(1.05, 1.0, 1.0, 1.0, im)
        lam_grid = np.linspace(1.0, lam_max, 250)
        v_grid = gent_cube_voltage(lam_grid, 1.0, 1.0, 1.0, im)
        curves.append(
            {
                "kind": "line",
                "x": lam_grid,
                "y": v_grid,
                "label": f"Analytical ($I_m={int(im)}$)",
                "color": colors[im],
            }
        )

        pred_lams, true_lams = [], []
        t0 = time.perf_counter()
        for v in voltages:
            cfg = default_config("uniform_cube")
            cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 3
            cfg.material.im = im
            cfg.material.voltage = float(v)
            cfg.solver.method = "lbfgs_flip"
            cfg.solver.epochs = 120
            cfg.solver.lr_u = 0.5
            mesh = build_mesh(cfg.geometry)
            model = build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed)
            trial = build_trial_function(cfg)
            res = solve_dem(model, trial, mesh, cfg, verbose=False)
            out = evaluate_solution(res.model, trial, cfg, nx=10, ny=10, nz=10)
            pred_lams.append(_lateral_stretch_cube(cfg, out))
            true_lams.append(gent_cube_stretch(float(v), 1.0, 1.0, 1.0, im))

            # Reproduce Report Figs 4, 5, 6: Im = 4, V = 1.0 kV (strict Strong-Wolfe convergence)
            if im == 4.0 and np.isclose(v, 1.0):
                cfg_hi = default_config("uniform_cube")
                cfg_hi.geometry.nx = cfg_hi.geometry.ny = cfg_hi.geometry.nz = 3
                cfg_hi.material.im = 4.0
                cfg_hi.material.voltage = 1.0
                cfg_hi.solver.method = "hybrid_adam_lbfgs"
                cfg_hi.solver.epochs = 50
                cfg_hi.solver.lr_u = 5e-3
                cfg_hi.solver.lr_phi = 5e-3
                cfg_hi.solver.lbfgs_steps = 2000
                cfg_hi.solver.lbfgs_lr = 1.0
                res_hi = solve_dem(
                    build_network(cfg_hi.network, cfg_hi.geometry, seed=cfg_hi.solver.seed),
                    build_trial_function(cfg_hi),
                    build_mesh(cfg_hi.geometry),
                    cfg_hi,
                    verbose=False,
                )
                out_hi = evaluate_solution(
                    res_hi.model, trial, cfg_hi, nx=48, ny=48, nz=48, compute_stress=False
                )
                plot_deformed_3d(
                    out_hi,
                    color_field="phi",
                    title=r"Uniform DE Cube Deformed Configuration ($I_m=4, \phi=1.0$ kV)",
                    save_path=ASSETS_DIR / "uniform_cube_deformed_3d.png",
                    elev=22.0,
                    azim=-42.0,
                )
                plot_energy_convergence(
                    res_hi,
                    title=r"Uniform DE Cube Energy Convergence ($I_m=4, \phi=1.0$ kV)",
                    save_path=ASSETS_DIR / "uniform_cube_convergence.png",
                )

        elapsed = time.perf_counter() - t0
        pred_arr = np.asarray(pred_lams)
        true_arr = np.asarray(true_lams)
        l2_err_pct = float(np.linalg.norm(pred_arr - true_arr) / np.linalg.norm(true_arr) * 100.0)
        max_err_pct = float(np.max(np.abs(pred_arr - true_arr) / true_arr) * 100.0)
        summary[f"Im={int(im)}"] = {
            "l2_rel_error_pct": round(l2_err_pct, 4),
            "max_rel_error_pct": round(max_err_pct, 4),
            "total_time_sec": round(elapsed, 2),
        }
        print(f"  Im={int(im)}: L2 rel err = {l2_err_pct:.4f}%, max err = {max_err_pct:.4f}% ({elapsed:.2f}s)")
        curves.append(
            {
                "kind": "scatter",
                "x": pred_arr,
                "y": voltages,
                "label": f"DEM ($I_m={int(im)}$)",
                "color": colors[im],
                "marker": "x",
                "s": 50,
            }
        )

    plot_voltage_stretch_curve(
        curves,
        xlabel=r"Lateral Stretch $\lambda$",
        ylabel=r"Applied Voltage $\phi$ (kV)",
        title="Result Verification: Uniform Gent DE Cube ($I_m = 3, 4, 5$)",
        save_path=ASSETS_DIR / "uniform_cube_validation.png",
    )
    return summary


def run_pull_in_instability() -> dict:
    print("\n=== 2. Electromechanical Pull-In Instability (Report Section 4.2: Joglekar 2014) ===")
    cfg_ref = default_config("pull_in_instability")
    H, mu, eps = cfg_ref.geometry.lz, cfg_ref.material.mu, cfg_ref.material.eps
    lam_c, v_c = neohookean_pull_in_critical(H, mu, eps)

    lz_unstable = np.linspace(0.01, lam_c, 250)
    lz_stable = np.linspace(lam_c, 1.0, 250)
    v_unstable = neohookean_slab_voltage(lz_unstable, H, mu, eps)
    v_stable = neohookean_slab_voltage(lz_stable, H, mu, eps)

    # Exact voltage sequence from Report Fig 9 / JamPaper/Exp.ipynb
    voltages = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 21.0, 22.0, 22.4, 22.5]
    pred_lz, true_lz = [], []
    t0 = time.perf_counter()
    for v in voltages:
        cfg = default_config("pull_in_instability")
        cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 3
        cfg.material.voltage = v
        cfg.solver.method = "lbfgs_flip"
        cfg.solver.epochs = 120
        cfg.solver.lr_u = 0.5
        mesh = build_mesh(cfg.geometry)
        model = build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed)
        trial = build_trial_function(cfg)
        res = solve_dem(model, trial, mesh, cfg, verbose=False)
        out = evaluate_solution(res.model, trial, cfg, nx=6, ny=6, nz=6)
        pred_lz.append(_thickness_stretch_slab(cfg, out))
        true_lz.append(neohookean_slab_stretch(v, H, mu, eps))
    elapsed = time.perf_counter() - t0

    pred_arr = np.asarray(pred_lz)
    true_arr = np.asarray(true_lz)
    l2_err_pct = float(np.linalg.norm(pred_arr - true_arr) / np.linalg.norm(true_arr) * 100.0)
    print(
        f"  Analytical pull-in: lam_c={lam_c:.4f}, V_c={v_c:.2f} kV | "
        f"L2 rel err across 15 voltages = {l2_err_pct:.4f}% ({elapsed:.2f}s)"
    )

    plot_voltage_stretch_curve(
        [
            {"kind": "line", "x": lz_stable, "y": v_stable, "label": "Analytical (Stable)", "color": "#2563eb"},
            {
                "kind": "line",
                "x": lz_unstable,
                "y": v_unstable,
                "label": "Analytical (Unstable)",
                "color": "#94a3b8",
                "ls": "--",
            },
            {
                "kind": "scatter",
                "x": [lam_c],
                "y": [v_c],
                "label": rf"Critical Pull-In ($\lambda_c={lam_c:.3f}, V_c={v_c:.2f}$ kV)",
                "color": "#16a34a",
                "marker": "D",
                "s": 60,
            },
            {
                "kind": "scatter",
                "x": pred_arr,
                "y": voltages,
                "label": "DEM Predictions",
                "color": "#dc2626",
                "marker": "x",
                "s": 50,
            },
        ],
        xlabel=r"Thickness Stretch $\lambda_z$",
        ylabel=r"Applied Voltage $\phi$ (kV)",
        title="Instability Parameter Plot: DEM vs. Joglekar (2014)",
        save_path=ASSETS_DIR / "pull_in_instability.png",
    )
    return {
        "analytical_lam_c": round(lam_c, 5),
        "analytical_v_c_kV": round(v_c, 3),
        "l2_rel_error_pct": round(l2_err_pct, 4),
        "total_time_sec": round(elapsed, 2),
    }


def run_3d_actuators() -> dict:
    print("\n=== 3. 3D Complex Actuator Geometries ===")
    stats = {}

    # 3a. Bilayer Bending Actuator (Report Section 4.3, Fig 11: L=20, B=4, 2*t0=1, V=3.2 kV)
    cfg_bi = default_config("bilayer_bending")
    cfg_bi.geometry.nx, cfg_bi.geometry.ny, cfg_bi.geometry.nz = 12, 2, 2
    cfg_bi.network.u_hidden_dims = [16, 16]
    cfg_bi.network.enforce_y_symmetry = True
    cfg_bi.solver.method = "bfgs"
    cfg_bi.solver.epochs = 0
    cfg_bi.solver.lbfgs_steps = 2000
    mesh = build_mesh(cfg_bi.geometry)
    model = build_network(cfg_bi.network, cfg_bi.geometry, seed=cfg_bi.solver.seed)
    trial = build_trial_function(cfg_bi)
    res_bi = solve_dem(model, trial, mesh, cfg_bi, verbose=False)
    out_bi = evaluate_solution(res_bi.model, trial, cfg_bi, nx=28, ny=8, nz=6)
    out_bi_hi = evaluate_solution(res_bi.model, trial, cfg_bi, nx=80, ny=24, nz=16, compute_stress=False)
    tip_mask = np.isclose(out_bi.coords[:, 0], cfg_bi.geometry.xmax)
    tip_uz = float(out_bi.u[tip_mask, 2].mean())
    plot_deformed_3d(
        out_bi_hi,
        color_field="uz",
        title=f"Bilayer DE Cantilever Bending (V={cfg_bi.material.voltage} kV, tip $u_z$={tip_uz:.2f} mm)",
        save_path=ASSETS_DIR / "bilayer_bending_3d.png",
        elev=15.0,
        azim=-40.0,
    )
    stats["bilayer_bending"] = {
        "tip_uz_mm": round(tip_uz, 4),
        "max_von_mises": round(float(out_bi.von_mises.max()), 2),
        "wall_time_sec": round(res_bi.wall_time_sec, 2),
    }
    print(f"  Bilayer Bending: tip u_z = {tip_uz:.4f} mm ({res_bi.wall_time_sec:.2f}s)")

    # 3b. Anisotropic Fiber-Reinforced Beam (Sharma & Joglekar 2019)
    cfg_an = default_config("anisotropic_beam")
    cfg_an.geometry.nx, cfg_an.geometry.ny, cfg_an.geometry.nz = 15, 2, 2
    cfg_an.network.u_hidden_dims = [20, 20]
    cfg_an.solver.method = "bfgs"
    cfg_an.solver.kappa_warmup = 100.0
    cfg_an.solver.epochs = 0
    cfg_an.solver.lbfgs_steps = 24000
    mesh = build_mesh(cfg_an.geometry)
    model = build_network(cfg_an.network, cfg_an.geometry, seed=cfg_an.solver.seed)
    trial = build_trial_function(cfg_an)
    res_an = solve_dem(model, trial, mesh, cfg_an, verbose=True)
    out_an = evaluate_solution(res_an.model, trial, cfg_an, nx=30, ny=8, nz=6)
    out_an_hi = evaluate_solution(res_an.model, trial, cfg_an, nx=90, ny=24, nz=16, compute_stress=False)
    max_umag = float(np.linalg.norm(out_an.u, axis=1).max())
    plot_deformed_3d(
        out_an_hi,
        color_field="umag",
        title=f"Anisotropic Rivlin Segmented DE Beam ($\\theta={cfg_an.material.fiber_angle_deg}^\\circ$, V={cfg_an.material.voltage} kV)",
        save_path=ASSETS_DIR / "anisotropic_beam_3d.png",
        elev=18.0,
        azim=-42.0,
    )
    stats["anisotropic_beam"] = {
        "max_disp_mm": round(max_umag, 4),
        "fiber_angle_deg": cfg_an.material.fiber_angle_deg,
        "converged": res_an.converged,
        "wall_time_sec": round(res_an.wall_time_sec, 2),
    }
    print(f"  Anisotropic Beam: max ||u|| = {max_umag:.4f} mm ({res_an.wall_time_sec:.2f}s)")

    # 3c. Circular DE Membrane (Cylindrical Gent Model)
    cfg_cm = default_config("circular_membrane")
    cfg_cm.geometry.nx, cfg_cm.geometry.ny, cfg_cm.geometry.nz = 6, 8, 2
    cfg_cm.network.u_hidden_dims = [24, 24, 24]
    cfg_cm.solver.method = "hybrid_adam_lbfgs"
    cfg_cm.solver.epochs = 50
    cfg_cm.solver.lr_u = 3e-3
    cfg_cm.solver.lr_phi = 3e-3
    cfg_cm.solver.lbfgs_steps = 15000
    cfg_cm.solver.lbfgs_lr = 1.0
    mesh = build_mesh(cfg_cm.geometry)
    model = build_network(cfg_cm.network, cfg_cm.geometry, seed=cfg_cm.solver.seed)
    trial = build_trial_function(cfg_cm)
    res_cm = solve_dem(model, trial, mesh, cfg_cm, verbose=True)
    out_cm = evaluate_solution(res_cm.model, trial, cfg_cm, nx=14, ny=24, nz=4)
    out_cm_hi = evaluate_solution(res_cm.model, trial, cfg_cm, nx=36, ny=72, nz=12, compute_stress=False)
    center_mask = np.hypot(out_cm.coords[:, 0], out_cm.coords[:, 1]) < 1e-6
    center_uz = float(out_cm.u[center_mask, 2].mean())
    plot_deformed_3d(
        out_cm_hi,
        color_field="uz",
        title=f"Clamped Circular Gent DE Membrane (V={cfg_cm.material.voltage} kV, center $u_z$={center_uz:.3f} mm)",
        save_path=ASSETS_DIR / "circular_membrane_3d.png",
        elev=28.0,
        azim=-35.0,
        is_cylinder=True,
    )
    stats["circular_membrane"] = {
        "center_uz_mm": round(center_uz, 4),
        "max_von_mises": round(float(out_cm.von_mises.max()), 2),
        "converged": res_cm.converged,
        "wall_time_sec": round(res_cm.wall_time_sec, 2),
    }
    print(f"  Circular Membrane: center u_z = {center_uz:.4f} mm ({res_cm.wall_time_sec:.2f}s)")
    return stats


def run_ablations() -> dict:
    print("\n=== 4. ML Ablation Studies (Architecture, Optimizer, Quadrature) ===")
    v_test = 0.8
    im = 4.0
    lam_true = gent_cube_stretch(v_test, 1.0, 1.0, 1.0, im)

    # 4a. Architecture & Quadrature Ablation (using L-BFGS so differences reflect representation & integration)
    arch_variants = [
        ("Dual MLP (Gauss-2)", "dual", False, "gauss2"),
        ("Shared Trunk (Gauss-2)", "shared", False, "gauss2"),
        ("Dual + Fourier (Gauss-2)", "dual", True, "gauss2"),
        ("Dual MLP (Trapezoidal)", "dual", False, "trapezoidal"),
        ("Dual MLP (Gauss-3)", "dual", False, "gauss3"),
    ]
    arch_labels, arch_errs, arch_times = [], [], []
    arch_summary = {}
    for label, arch, fourier, quad in arch_variants:
        cfg = default_config("uniform_cube")
        cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 3
        cfg.geometry.quadrature = quad
        cfg.material.voltage = v_test
        cfg.material.im = im
        cfg.network.architecture = arch
        cfg.network.use_fourier_features = fourier
        cfg.network.fourier_scale = 0.1
        cfg.solver.method = "lbfgs_flip"
        cfg.solver.epochs = 100
        cfg.solver.lr_u = 0.5
        mesh = build_mesh(cfg.geometry)
        model = build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed)
        trial = build_trial_function(cfg)
        res = solve_dem(model, trial, mesh, cfg, verbose=False)
        out = evaluate_solution(res.model, trial, cfg, nx=6, ny=6, nz=6)
        lam_pred = _lateral_stretch_cube(cfg, out)
        err_pct = abs(lam_pred - lam_true) / lam_true * 100.0
        arch_labels.append(label)
        arch_errs.append(err_pct)
        arch_times.append(res.wall_time_sec)
        arch_summary[label] = {
            "rel_error_pct": round(err_pct, 4),
            "wall_time_sec": round(res.wall_time_sec, 2),
            "num_quad_pts": mesh.num_points,
        }
        print(f"  [Arch/Quad] {label:26s}: err={err_pct:.4f}%, time={res.wall_time_sec:.2f}s ({mesh.num_points} pts)")

    plot_ablation_bar(
        arch_labels,
        arch_errs,
        arch_times,
        title=f"Architecture & Quadrature Ablation (Gent Cube, V={v_test} kV, $I_m=4$)",
        save_path=ASSETS_DIR / "ablation_architecture_quadrature.png",
    )

    # 4b. Saddle-Point Optimizer Ablation
    opt_variants = [
        ("SGDA-Adam + Cosine", "sgda_adam", 400, 0),
        ("Alternating Adam", "alternating_adam", 400, 0),
        ("Hybrid Adam + L-BFGS", "hybrid_adam_lbfgs", 200, 60),
        ("L-BFGS Saddle-Point", "lbfgs_flip", 100, 0),
    ]
    opt_labels, opt_errs, opt_times = [], [], []
    opt_summary = {}
    for label, method, epochs, lbfgs_steps in opt_variants:
        cfg = default_config("uniform_cube")
        cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 3
        cfg.material.voltage = v_test
        cfg.material.im = im
        cfg.solver.method = method
        cfg.solver.epochs = epochs
        cfg.solver.lbfgs_steps = lbfgs_steps
        if method == "lbfgs_flip":
            cfg.solver.lr_u = 0.5
        mesh = build_mesh(cfg.geometry)
        model = build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed)
        trial = build_trial_function(cfg)
        res = solve_dem(model, trial, mesh, cfg, verbose=False)
        out = evaluate_solution(res.model, trial, cfg, nx=6, ny=6, nz=6)
        lam_pred = _lateral_stretch_cube(cfg, out)
        err_pct = abs(lam_pred - lam_true) / lam_true * 100.0
        opt_labels.append(label)
        opt_errs.append(err_pct)
        opt_times.append(res.wall_time_sec)
        opt_summary[label] = {
            "rel_error_pct": round(err_pct, 4),
            "wall_time_sec": round(res.wall_time_sec, 2),
        }
        print(f"  [Optimizer] {label:24s}: err={err_pct:.4f}%, time={res.wall_time_sec:.2f}s")

    plot_ablation_bar(
        opt_labels,
        opt_errs,
        opt_times,
        title=f"Saddle-Point Optimizer Ablation (Gent Cube, V={v_test} kV, $I_m=4$)",
        save_path=ASSETS_DIR / "ablation_optimizers.png",
    )
    return {"architecture_quadrature": arch_summary, "optimizers": opt_summary}


def run_parametric_dem_benchmark() -> dict:
    print("\n=== 5. Parametric DEM (Amortized Voltage Surrogate) ===")
    cfg = default_config("uniform_cube")
    cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 2
    cfg.material.im = 4.0
    cfg.network.param_dim = 1
    cfg.network.u_hidden_dims = [32, 32, 32]
    cfg.network.phi_hidden_dims = [24, 24]
    cfg.solver.epochs = 100
    cfg.solver.lr_u = 5e-3
    cfg.solver.lr_phi = 5e-3
    cfg.solver.lbfgs_steps = 750
    cfg.solver.lbfgs_lr = 1.0

    mesh = build_mesh(cfg.geometry)
    model = build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed)
    trial = build_trial_function(cfg)
    res = train_parametric_dem(
        model, trial, mesh, cfg, v_min=0.0, v_max=1.0, n_voltages_per_step=8, verbose=False
    )

    test_voltages = np.linspace(0.05, 1.0, 25)
    bounds = (
        cfg.geometry.xmin,
        cfg.geometry.xmax,
        cfg.geometry.ymin,
        cfg.geometry.ymax,
        cfg.geometry.zmin,
        cfg.geometry.zmax,
    )
    pred_lams, infer_ms = predict_parametric_stretch(res, trial, test_voltages, bounds, axis=0)
    true_lams = np.array([gent_cube_stretch(float(v), 1.0, 1.0, 1.0, 4.0) for v in test_voltages])
    l2_err_pct = float(np.linalg.norm(pred_lams - true_lams) / np.linalg.norm(true_lams) * 100.0)
    print(
        f"  Parametric DEM: trained in {res.wall_time_sec:.2f}s | "
        f"25-voltage sweep inferred in {infer_ms:.2f} ms | L2 rel err = {l2_err_pct:.4f}%"
    )

    lam_grid = np.linspace(1.0, float(true_lams.max()) * 1.02, 200)
    v_grid = gent_cube_voltage(lam_grid, 1.0, 1.0, 1.0, 4.0)
    plot_voltage_stretch_curve(
        [
            {"kind": "line", "x": lam_grid, "y": v_grid, "label": "Analytical ($I_m=4$)", "color": "#2563eb"},
            {
                "kind": "scatter",
                "x": pred_lams,
                "y": test_voltages,
                "label": f"Parametric DEM (25 voltages in {infer_ms:.1f} ms)",
                "color": "#dc2626",
                "marker": "o",
                "s": 36,
            },
        ],
        xlabel=r"Lateral Stretch $\lambda$",
        ylabel=r"Applied Voltage $\phi$ (kV)",
        title="Parametric DEM Surrogate: Single-Model Zero-Retrain Voltage Sweep",
        save_path=ASSETS_DIR / "parametric_dem.png",
    )
    return {
        "train_time_sec": round(res.wall_time_sec, 2),
        "sweep_25_voltages_ms": round(infer_ms, 2),
        "l2_rel_error_pct": round(l2_err_pct, 4),
    }


def main() -> None:
    metrics = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cuda_available": torch.cuda.is_available(),
            "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        },
        "uniform_cube": run_uniform_cube_validation(),
        "pull_in_instability": run_pull_in_instability(),
        "3d_actuators": run_3d_actuators(),
        "ablations": run_ablations(),
        "parametric_dem": run_parametric_dem_benchmark(),
    }
    out_path = ASSETS_DIR / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nAll experiments complete! Saved metrics to {out_path}")


if __name__ == "__main__":
    main()
