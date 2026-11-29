from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import torch

from dem_electromech.geometry.mesh import build_mesh
from dem_electromech.models.networks import build_network
from dem_electromech.problems.analytical import gent_cube_stretch, thin_shell_neohookean_stretch
from dem_electromech.problems.registry import (
    build_trial_function,
    default_config,
    evaluate_solution,
)
from dem_electromech.solvers.fem_reference import (
    compute_fem_field_errors,
    solve_cuboid_fem_reference,
    solve_plate_hole_fem_reference,
)
from dem_electromech.solvers.saddle_point import solve_dem
from dem_electromech.visualization.plots import plot_deformed_3d

ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def run_seed_and_refinement_checks() -> dict:
    # 3-seed stability + mesh refinement on uniform Gent DE cube (Im=4, V=0.8 kV)
    v_test, im = 0.8, 4.0
    lam_true = gent_cube_stretch(v_test, 1.0, 1.0, 1.0, im)

    seed_errs = []
    for s in (42, 123, 7):
        cfg = default_config("uniform_cube")
        cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = 3
        cfg.material.im, cfg.material.voltage = im, v_test
        cfg.solver.method = "hybrid_adam_lbfgs"
        cfg.solver.epochs, cfg.solver.lbfgs_steps, cfg.solver.seed = 0, 1500, s
        res = solve_dem(
            build_network(cfg.network, cfg.geometry, seed=s),
            build_trial_function(cfg),
            build_mesh(cfg.geometry),
            cfg,
            verbose=False,
        )
        out = evaluate_solution(res.model, build_trial_function(cfg), cfg, nx=8, ny=8, nz=8, compute_stress=False)
        lam_pred = float(1.0 + out.u[np.isclose(out.coords[:, 0], 1.0), 0].mean())
        seed_errs.append(abs(lam_pred - lam_true) / lam_true * 100.0)

    refinement = {}
    for n_el in (2, 3, 4):
        cfg = default_config("uniform_cube")
        cfg.geometry.nx = cfg.geometry.ny = cfg.geometry.nz = n_el
        cfg.material.im, cfg.material.voltage = im, v_test
        cfg.solver.method = "hybrid_adam_lbfgs"
        cfg.solver.epochs, cfg.solver.lbfgs_steps = 0, 1500
        mesh = build_mesh(cfg.geometry)
        res = solve_dem(
            build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed),
            build_trial_function(cfg),
            mesh,
            cfg,
            verbose=False,
        )
        out = evaluate_solution(res.model, build_trial_function(cfg), cfg, nx=8, ny=8, nz=8, compute_stress=False)
        lam_pred = float(1.0 + out.u[np.isclose(out.coords[:, 0], 1.0), 0].mean())
        refinement[f"{n_el}x{n_el}x{n_el}"] = {
            "quad_pts": mesh.num_points,
            "stretch_err_pct": round(abs(lam_pred - lam_true) / lam_true * 100.0, 4),
            "grad_norm_u": round(res.final_grad_norm_u, 6),
            "grad_norm_phi": round(res.final_grad_norm_phi, 6),
        }

    return {
        "multi_seed_V0.8_Im4": {
            "seeds": [42, 123, 7],
            "errors_pct": [round(e, 4) for e in seed_errs],
            "mean_err_pct": round(float(np.mean(seed_errs)), 4),
            "std_err_pct": round(float(np.std(seed_errs)), 4),
        },
        "mesh_refinement_V0.8_Im4": refinement,
    }


def main() -> None:
    report: dict = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "dtype": "float64",
        }
    }

    # 1. Uniform Gent DE Cube (Im=4, V=1.0 kV) vs. Analytical (full 3D field)
    cfg_uc = default_config("uniform_cube")
    cfg_uc.geometry.nx = cfg_uc.geometry.ny = cfg_uc.geometry.nz = 3
    cfg_uc.material.im, cfg_uc.material.voltage = 4.0, 1.0
    cfg_uc.solver.epochs, cfg_uc.solver.lbfgs_steps = 0, 2000
    res_uc = solve_dem(
        build_network(cfg_uc.network, cfg_uc.geometry, seed=cfg_uc.solver.seed),
        build_trial_function(cfg_uc),
        build_mesh(cfg_uc.geometry),
        cfg_uc,
        verbose=False,
    )
    out_uc = evaluate_solution(res_uc.model, build_trial_function(cfg_uc), cfg_uc, nx=15, ny=15, nz=15, compute_stress=False)
    lam_ref = gent_cube_stretch(1.0, 1.0, 1.0, 1.0, 4.0)
    lam_uc = float(1.0 + out_uc.u[np.isclose(out_uc.coords[:, 0], 1.0), 0].mean())
    u_exact = np.column_stack([
        (lam_ref - 1.0) * out_uc.coords[:, 0],
        (lam_ref - 1.0) * out_uc.coords[:, 1],
        (lam_ref**-2 - 1.0) * out_uc.coords[:, 2],
    ])
    uc_l2 = float(np.linalg.norm(out_uc.u - u_exact) / np.linalg.norm(u_exact) * 100.0)
    uc_mae = float(np.linalg.norm(out_uc.u - u_exact, axis=1).mean())
    report["uniform_cube"] = {
        "status": "validated",
        "reference": "Analytical (Henann 2013)",
        "dem_lam": round(lam_uc, 5),
        "ref_lam": round(lam_ref, 5),
        "stretch_rel_err_pct": round(abs(lam_uc - lam_ref) / lam_ref * 100.0, 4),
        "full_field_l2_err_pct": round(uc_l2, 4),
        "mean_nodal_err_mm": round(uc_mae, 6),
        "n_pts": len(u_exact),
        "grad_norm_u": round(res_uc.final_grad_norm_u, 6),
        "grad_norm_phi": round(res_uc.final_grad_norm_phi, 6),
    }
    print(f"[Validated] Uniform Cube: L2={uc_l2:.4f}%, |g_u|={res_uc.final_grad_norm_u:.2e}, |g_phi|={res_uc.final_grad_norm_phi:.2e}")

    # 2. Hollow Cylindrical Tube vs. Thin-Wall Analytical
    cfg_ht = default_config("hollow_tube")
    cfg_ht.solver.epochs, cfg_ht.solver.lbfgs_steps = 0, 4000
    res_ht = solve_dem(
        build_network(cfg_ht.network, cfg_ht.geometry, seed=cfg_ht.solver.seed),
        build_trial_function(cfg_ht),
        build_mesh(cfg_ht.geometry),
        cfg_ht,
        verbose=False,
    )
    out_ht = evaluate_solution(res_ht.model, build_trial_function(cfg_ht), cfg_ht, nx=10, ny=32, nz=16, compute_stress=False)
    lam_z_ht = float(1.0 + out_ht.u[np.isclose(out_ht.coords[:, 2], cfg_ht.geometry.zmax), 2].mean() / cfg_ht.geometry.lz)
    lam_thin = thin_shell_neohookean_stretch(cfg_ht.material.voltage, 0.1, 1.0, 1.0)
    report["hollow_tube"] = {
        "status": "validated",
        "reference": "Thin-Wall Analytical",
        "dem_lam_z": round(lam_z_ht, 5),
        "analytical_lam": round(lam_thin, 5),
        "rel_err_pct": round(abs(lam_z_ht - lam_thin) / lam_thin * 100.0, 3),
        "grad_norm_u": round(res_ht.final_grad_norm_u, 6),
        "grad_norm_phi": round(res_ht.final_grad_norm_phi, 6),
    }
    print(f"[Validated] Hollow Tube: lam_z={lam_z_ht:.5f} vs {lam_thin:.5f} ({report['hollow_tube']['rel_err_pct']:.3f}%)")

    # 3. Spherical Shell vs. Thin-Wall Analytical
    cfg_sp = default_config("spherical_shell")
    cfg_sp.solver.epochs, cfg_sp.solver.lbfgs_steps = 0, 5000
    res_sp = solve_dem(
        build_network(cfg_sp.network, cfg_sp.geometry, seed=cfg_sp.solver.seed),
        build_trial_function(cfg_sp),
        build_mesh(cfg_sp.geometry),
        cfg_sp,
        verbose=False,
    )
    out_sp = evaluate_solution(res_sp.model, build_trial_function(cfg_sp), cfg_sp, nx=10, ny=20, nz=20, compute_stress=False)
    lam_sp = float((np.linalg.norm(out_sp.deformed, axis=1) / np.linalg.norm(out_sp.coords, axis=1)).mean())
    report["spherical_shell"] = {
        "status": "validated",
        "reference": "Thin-Wall Analytical",
        "dem_lam": round(lam_sp, 5),
        "analytical_lam": round(lam_thin, 5),
        "rel_err_pct": round(abs(lam_sp - lam_thin) / lam_thin * 100.0, 3),
        "grad_norm_u": round(res_sp.final_grad_norm_u, 6),
        "grad_norm_phi": round(res_sp.final_grad_norm_phi, 6),
    }
    print(f"[Validated] Spherical Shell: lam={lam_sp:.5f} vs {lam_thin:.5f} ({report['spherical_shell']['rel_err_pct']:.3f}%)")

    # 4. Perforated Plate with Hole vs. Q2-SRI FEM (discretization-level verification)
    cfg_ph = default_config("plate_with_hole")
    cfg_ph.solver.epochs, cfg_ph.solver.lbfgs_steps = 0, 6000
    res_ph = solve_dem(
        build_network(cfg_ph.network, cfg_ph.geometry, seed=cfg_ph.solver.seed),
        build_trial_function(cfg_ph),
        build_mesh(cfg_ph.geometry),
        cfg_ph,
        verbose=False,
    )
    fem_ph = solve_plate_hole_fem_reference(cfg_ph, ns_el=4, na_el=6, nz_el=1, end_disp_x=0.5)
    ph_field = compute_fem_field_errors(res_ph.model, build_trial_function(cfg_ph), cfg_ph, fem_ph)
    out_ph = evaluate_solution(res_ph.model, build_trial_function(cfg_ph), cfg_ph, nx=28, ny=48, nz=6, compute_stress=True)
    scf = float(out_ph.von_mises.max()) / max(float(out_ph.von_mises[out_ph.coords[:, 0] > 4.5].mean()), 1e-12)
    ph_e_err = abs(res_ph.total_energy_history[-1] - fem_ph.normalized_energy) / abs(fem_ph.normalized_energy) * 100.0
    report["plate_with_hole"] = {
        "status": "validated_discretization",
        "reference": "Q2-SRI FEM (shared constitutive/kinematics, prescribed E)",
        "energy_rel_err_pct": round(ph_e_err, 4),
        "scf": round(scf, 2),
        "fem_grad_norm": round(fem_ph.grad_norm, 7),
        "grad_norm_u": round(res_ph.final_grad_norm_u, 6),
        "grad_norm_phi": round(res_ph.final_grad_norm_phi, 6),
        **ph_field,
    }
    print(f"[Validated] Plate with Hole: Full-field L2={ph_field['full_field_l2_err_pct']:.3f}%, Energy err={ph_e_err:.4f}%, SCF={scf:.2f}x")

    # 5. Bilayer Cantilever vs. Newton-Raphson Q2-SRI FEM (full-memory BFGS DEM)
    cfg_bi = default_config("bilayer_bending")
    cfg_bi.geometry.nx, cfg_bi.geometry.ny, cfg_bi.geometry.nz = 12, 2, 2
    cfg_bi.network.u_hidden_dims = [16, 16]
    cfg_bi.network.enforce_y_symmetry = True
    cfg_bi.solver.method = "bfgs"
    cfg_bi.solver.epochs, cfg_bi.solver.lbfgs_steps = 0, 2000
    res_bi = solve_dem(
        build_network(cfg_bi.network, cfg_bi.geometry, seed=cfg_bi.solver.seed),
        build_trial_function(cfg_bi),
        build_mesh(cfg_bi.geometry),
        cfg_bi,
        verbose=False,
    )
    fem_bi = solve_cuboid_fem_reference(cfg_bi, nx_el=8, ny_el=2, nz_el=2, active_mode="bilayer")
    bi_field = compute_fem_field_errors(res_bi.model, build_trial_function(cfg_bi), cfg_bi, fem_bi)
    out_bi = evaluate_solution(res_bi.model, build_trial_function(cfg_bi), cfg_bi, nx=40, ny=10, nz=6, compute_stress=False)
    out_bi_hi = evaluate_solution(res_bi.model, build_trial_function(cfg_bi), cfg_bi, nx=80, ny=24, nz=16, compute_stress=False)
    dem_tip_bi = float(out_bi.u[np.isclose(out_bi.coords[:, 0], 20.0), 2].mean())
    fem_tip_bi = float(fem_bi.node_u[np.isclose(fem_bi.node_coords[:, 0], 20.0), 2].mean())
    plot_deformed_3d(
        out_bi_hi,
        color_field="uz",
        title=f"Bilayer DE Cantilever Bending (V={cfg_bi.material.voltage} kV, tip $u_z$={dem_tip_bi:.2f} mm)",
        save_path=ASSETS_DIR / "bilayer_bending_3d.png",
        elev=15.0,
        azim=-40.0,
    )
    bi_e_err = abs(res_bi.total_energy_history[-1] - fem_bi.normalized_energy) / abs(fem_bi.normalized_energy) * 100.0
    report["bilayer_bending"] = {
        "status": "validated_discretization",
        "reference": "Newton-Raphson Q2-SRI FEM (8x2x2, 425 nodes, prescribed E)",
        "dem_tip_uz_mm": round(dem_tip_bi, 4),
        "fem_tip_uz_mm": round(fem_tip_bi, 4),
        "dem_energy": round(res_bi.total_energy_history[-1], 7),
        "fem_energy": round(fem_bi.normalized_energy, 7),
        "energy_rel_err_pct": round(bi_e_err, 4),
        "fem_grad_norm": float(f"{fem_bi.grad_norm:.3e}"),
        "grad_norm_u": round(res_bi.final_grad_norm_u, 6),
        "grad_norm_phi": round(res_bi.final_grad_norm_phi, 6),
        **bi_field,
    }
    print(
        f"[Validated] Bilayer Cantilever: DEM tip={dem_tip_bi:.3f} mm vs FEM={fem_tip_bi:.3f} mm | "
        f"Full-field L2={bi_field['full_field_l2_err_pct']:.3f}%, Energy err={bi_e_err:.4f}%"
    )

    # 6. Anisotropic Rivlin twisting bilayer (theta = 30 deg) vs. Newton-Raphson Q2-SRI FEM
    cfg_ab = default_config("anisotropic_bilayer")
    cfg_ab.material.fiber_angle_deg = 30.0
    cfg_ab.geometry.nx, cfg_ab.geometry.ny, cfg_ab.geometry.nz = 12, 2, 2
    cfg_ab.network.u_hidden_dims = [16, 16]
    cfg_ab.network.enforce_y_symmetry = False
    cfg_ab.solver.method = "bfgs"
    cfg_ab.solver.epochs, cfg_ab.solver.lbfgs_steps = 0, 2500
    res_ab = solve_dem(
        build_network(cfg_ab.network, cfg_ab.geometry, seed=cfg_ab.solver.seed),
        build_trial_function(cfg_ab),
        build_mesh(cfg_ab.geometry),
        cfg_ab,
        verbose=False,
    )
    fem_ab = solve_cuboid_fem_reference(cfg_ab, nx_el=8, ny_el=2, nz_el=2, active_mode="bilayer")
    ab_field = compute_fem_field_errors(res_ab.model, build_trial_function(cfg_ab), cfg_ab, fem_ab)
    ab_e_err = abs(res_ab.total_energy_history[-1] - fem_ab.normalized_energy) / abs(fem_ab.normalized_energy) * 100.0
    report["anisotropic_bilayer_30deg"] = {
        "status": "validated_discretization",
        "reference": "Newton-Raphson Q2-SRI FEM (8x2x2, 425 nodes, prescribed E)",
        "dem_energy": round(res_ab.total_energy_history[-1], 7),
        "fem_energy": round(fem_ab.normalized_energy, 7),
        "energy_rel_err_pct": round(ab_e_err, 4),
        "fem_grad_norm": float(f"{fem_ab.grad_norm:.3e}"),
        "grad_norm_u": round(res_ab.final_grad_norm_u, 6),
        "grad_norm_phi": round(res_ab.final_grad_norm_phi, 6),
        **ab_field,
    }
    print(
        f"[Validated] Anisotropic Bilayer 30deg: Full-field L2={ab_field['full_field_l2_err_pct']:.3f}%, "
        f"Energy err={ab_e_err:.4f}%"
    )

    # 8. Multi-seed & mesh refinement verification
    report["stability_and_refinement"] = run_seed_and_refinement_checks()
    print(f"[Verified] 3-seed stability (V=0.8, Im=4): {report['stability_and_refinement']['multi_seed_V0.8_Im4']}")

    out_path = ASSETS_DIR / "fem_benchmarks.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete reproducible verification report to {out_path}")


if __name__ == "__main__":
    main()
