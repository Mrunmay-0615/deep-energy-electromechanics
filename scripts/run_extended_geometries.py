from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dem_electromech.geometry.mesh import build_mesh
from dem_electromech.models.networks import build_network
from dem_electromech.problems.analytical import thin_shell_neohookean_stretch
from dem_electromech.problems.registry import (
    build_trial_function,
    default_config,
    evaluate_solution,
)
from dem_electromech.solvers.saddle_point import solve_dem
from dem_electromech.visualization.plots import plot_deformed_3d, plot_morphing_panel

ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def run_hollow_tube() -> dict:
    print("\n=== Extended 1: Hollow DE Cylindrical Tube (Annular Actuator) ===")
    cfg = default_config("hollow_tube")
    res = solve_dem(
        build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed),
        build_trial_function(cfg),
        build_mesh(cfg.geometry),
        cfg,
        verbose=True,
    )
    out_hi = evaluate_solution(
        res.model, build_trial_function(cfg), cfg, nx=14, ny=64, nz=32, compute_stress=False
    )
    r_ref = np.hypot(out_hi.coords[:, 0], out_hi.coords[:, 1])
    r_def = np.hypot(out_hi.deformed[:, 0], out_hi.deformed[:, 1])
    lam_r_mean = float((r_def / r_ref).mean())
    top_z = np.isclose(out_hi.coords[:, 2], cfg.geometry.zmax)
    lam_z = float(1.0 + out_hi.u[top_z, 2].mean() / cfg.geometry.lz)
    t_wall = cfg.geometry.rmax - cfg.geometry.rmin
    lam_thin = thin_shell_neohookean_stretch(cfg.material.voltage, t_wall, cfg.material.mu, cfg.material.eps)
    rel_err = abs(lam_z - lam_thin) / lam_thin * 100.0
    print(
        f"  Hollow Tube: lam_hoop={lam_r_mean:.4f}, lam_axial={lam_z:.4f} | "
        f"thin-wall analytical={lam_thin:.4f} (diff={rel_err:.2f}%, converged={res.converged})"
    )
    plot_deformed_3d(
        out_hi,
        color_field="phi",
        title=rf"Hollow DE Cylindrical Tube ($V={cfg.material.voltage}$, $\lambda_z={lam_z:.3f}$)",
        save_path=ASSETS_DIR / "hollow_tube_3d.png",
        elev=24.0,
        azim=-38.0,
        geom_kind="tube",
    )
    return {
        "lam_hoop": round(lam_r_mean, 4),
        "lam_axial": round(lam_z, 4),
        "thin_wall_analytical": round(lam_thin, 4),
        "rel_diff_pct": round(rel_err, 3),
        "converged": res.converged,
        "wall_time_sec": round(res.wall_time_sec, 2),
    }


def run_spherical_shell() -> dict:
    print("\n=== Extended 2: Spherical DE Shell / Balloon (3D Cutaway) ===")
    cfg = default_config("spherical_shell")
    res = solve_dem(
        build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed),
        build_trial_function(cfg),
        build_mesh(cfg.geometry),
        cfg,
        verbose=True,
    )
    out_hi = evaluate_solution(
        res.model, build_trial_function(cfg), cfg, nx=12, ny=28, nz=28, compute_stress=False
    )
    r_ref = np.linalg.norm(out_hi.coords, axis=1)
    r_def = np.linalg.norm(out_hi.deformed, axis=1)
    lam_pred = float((r_def / r_ref).mean())
    t_wall = cfg.geometry.rmax - cfg.geometry.rmin
    lam_thin = thin_shell_neohookean_stretch(cfg.material.voltage, t_wall, cfg.material.mu, cfg.material.eps)
    rel_err = abs(lam_pred - lam_thin) / lam_thin * 100.0
    print(
        f"  Spherical Shell: lam_pred={lam_pred:.4f} | thin-wall analytical={lam_thin:.4f} "
        f"(diff={rel_err:.2f}%, converged={res.converged})"
    )
    plot_deformed_3d(
        out_hi,
        color_field="phi",
        title=rf"Spherical DE Shell 3D Cutaway ($V={cfg.material.voltage}$, $\lambda={lam_pred:.3f}$)",
        save_path=ASSETS_DIR / "spherical_shell_3d.png",
        elev=24.0,
        azim=35.0,
        geom_kind="sphere",
    )
    return {
        "lam_pred": round(lam_pred, 4),
        "thin_wall_analytical": round(lam_thin, 4),
        "rel_diff_pct": round(rel_err, 3),
        "converged": res.converged,
        "wall_time_sec": round(res.wall_time_sec, 2),
    }


def run_plate_with_hole() -> dict:
    print("\n=== Extended 3: Perforated DE Plate with Central Hole (Von Mises SCF) ===")
    cfg = default_config("plate_with_hole")
    res = solve_dem(
        build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed),
        build_trial_function(cfg),
        build_mesh(cfg.geometry),
        cfg,
        verbose=True,
    )
    out_hi = evaluate_solution(
        res.model, build_trial_function(cfg), cfg, nx=28, ny=48, nz=6, compute_stress=True
    )
    max_vm = float(out_hi.von_mises.max())
    # Nominal far-field Von Mises stress near x = xmax
    far_field = out_hi.coords[:, 0] > 4.5
    nom_vm = float(out_hi.von_mises[far_field].mean())
    scf = max_vm / max(nom_vm, 1e-12)
    print(
        f"  Plate with Hole: max sigma_vM = {max_vm:.1f} Pa, far-field = {nom_vm:.1f} Pa, "
        f"SCF = {scf:.2f}x (converged={res.converged})"
    )
    plot_deformed_3d(
        out_hi,
        color_field="von_mises",
        title=rf"Perforated DE Plate: Von Mises Stress Concentration (SCF $\approx {scf:.2f}\times$)",
        save_path=ASSETS_DIR / "plate_with_hole_3d.png",
        elev=55.0,
        azim=-55.0,
        geom_kind="plate_with_hole",
    )
    return {
        "max_von_mises_Pa": round(max_vm, 2),
        "far_field_von_mises_Pa": round(nom_vm, 2),
        "stress_concentration_factor": round(scf, 3),
        "converged": res.converged,
        "wall_time_sec": round(res.wall_time_sec, 2),
    }


def run_fiber_angle_morphing() -> dict:
    print("\n=== Extended 4: Anisotropic Fiber-Angle Morphing Sweep (0, 30, 45, 90 deg) ===")
    angles = [0.0, 30.0, 45.0, 90.0]
    panels = []
    summary = {}
    for theta in angles:
        cfg = default_config("anisotropic_bilayer")
        cfg.material.fiber_angle_deg = theta
        cfg.network.enforce_y_symmetry = theta in (0.0, 90.0)
        cfg.solver.lbfgs_steps = 4000
        res = solve_dem(
            build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed),
            build_trial_function(cfg),
            build_mesh(cfg.geometry),
            cfg,
            verbose=False,
        )
        out_hi = evaluate_solution(
            res.model, build_trial_function(cfg), cfg, nx=60, ny=18, nz=12, compute_stress=False
        )
        tip = np.isclose(out_hi.coords[:, 0], cfg.geometry.xmax)
        tip_pos_y = tip & (out_hi.coords[:, 1] > 1.5)
        tip_neg_y = tip & (out_hi.coords[:, 1] < -1.5)
        uz_mean = float(out_hi.u[tip, 2].mean())
        twist_diff = float(out_hi.u[tip_pos_y, 2].mean() - out_hi.u[tip_neg_y, 2].mean())
        print(
            f"  theta={theta:4.0f} deg | tip u_z={uz_mean:+.3f} mm | "
            f"twist delta_uz={twist_diff:+.3f} mm | converged={res.converged} ({res.wall_time_sec:.1f}s)"
        )
        panels.append((rf"$\theta={int(theta)}^\circ$ (tip $u_z={uz_mean:.2f}$, twist $\Delta u_z={twist_diff:+.2f}$)", out_hi))
        summary[f"theta={int(theta)}"] = {
            "tip_uz_mm": round(uz_mean, 4),
            "tip_twist_delta_uz_mm": round(twist_diff, 4),
            "converged": res.converged,
            "wall_time_sec": round(res.wall_time_sec, 2),
        }

    plot_morphing_panel(
        panels,
        title="Anisotropic Rivlin DE Bilayer Morphing: Pure Bending to Helical Twisting",
        save_path=ASSETS_DIR / "fiber_morphing_panel.png",
    )
    return summary


def main() -> None:
    ext = {
        "hollow_tube": run_hollow_tube(),
        "spherical_shell": run_spherical_shell(),
        "plate_with_hole": run_plate_with_hole(),
        "fiber_angle_morphing": run_fiber_angle_morphing(),
    }
    metrics_path = ASSETS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics["extended_geometries"] = ext
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved extended geometry metrics to {metrics_path}")


if __name__ == "__main__":
    main()
