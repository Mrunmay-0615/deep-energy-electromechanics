from __future__ import annotations

import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LightSource, Normalize

from dem_electromech.config import ExperimentConfig
from dem_electromech.geometry.mesh import build_mesh
from dem_electromech.models.networks import build_network
from dem_electromech.problems.registry import (
    build_trial_function,
    default_config,
    evaluate_solution,
)
from dem_electromech.solvers.saddle_point import solve_dem

ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _plot_cuboid_panel(
    outs: list[tuple[str, object]],
    save_path: Path,
    suptitle: str,
    elev: float = 20.0,
    azim: float = -55.0,
) -> None:
    ncols = len(outs)
    fig = plt.figure(figsize=(16.5, 8.0), dpi=160)
    umax = max(float(np.linalg.norm(o.u, axis=1).max()) for _, o in outs)
    norm = Normalize(vmin=0.0, vmax=max(umax, 1e-6))
    cmap = plt.get_cmap("turbo")
    ls = LightSource(azdeg=315, altdeg=45)

    for idx, (label, out) in enumerate(outs, start=1):
        nx, ny, nz = out.grid_shape
        X = out.deformed[:, 0].reshape(nx, ny, nz)
        Y = out.deformed[:, 1].reshape(nx, ny, nz)
        Z = out.deformed[:, 2].reshape(nx, ny, nz)
        C = np.linalg.norm(out.u, axis=1).reshape(nx, ny, nz)

        faces = [
            (X[:, :, 0], Y[:, :, 0], Z[:, :, 0], C[:, :, 0]),
            (X[:, :, -1], Y[:, :, -1], Z[:, :, -1], C[:, :, -1]),
            (X[:, 0, :], Y[:, 0, :], Z[:, 0, :], C[:, 0, :]),
            (X[:, -1, :], Y[:, -1, :], Z[:, -1, :], C[:, -1, :]),
            (X[0, :, :], Y[0, :, :], Z[0, :, :], C[0, :, :]),
            (X[-1, :, :], Y[-1, :, :], Z[-1, :, :], C[-1, :, :]),
        ]
        # Identical bounds and aspect for both studio and heatmap axes
        pad_x = max(0.05 * float(np.ptp(X)), 0.2)
        pad_y = max(0.05 * float(np.ptp(Y)), 0.2)
        pad_z = max(0.05 * float(np.ptp(Z)), 0.2)
        xlim = (float(X.min()) - pad_x, float(X.max()) + pad_x)
        ylim = (float(Y.min()) - pad_y, float(Y.max()) + pad_y)
        zlim = (float(Z.min()) - pad_z, float(Z.max()) + pad_z)
        aspect = [xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]]

        # Row 1: Natural-light shaded 3D solid (exact geometry/view replica of Row 2)
        ax_s = fig.add_subplot(2, ncols, idx, projection="3d")
        for xf, yf, zf, _ in faces:
            ax_s.plot_surface(
                xf,
                yf,
                zf,
                color=(0.38, 0.54, 0.72),
                rstride=1,
                cstride=1,
                linewidth=0,
                edgecolor="none",
                antialiased=True,
                shade=True,
                lightsource=ls,
            )
        ax_s.set_title(label, fontsize=11, pad=6)
        ax_s.set_xlim(*xlim)
        ax_s.set_ylim(*ylim)
        ax_s.set_zlim(*zlim)
        ax_s.set_box_aspect(aspect)
        ax_s.view_init(elev=elev, azim=azim)
        ax_s.set_xlabel("X [mm]", fontsize=8)
        ax_s.set_ylabel("Y [mm]", fontsize=8)
        ax_s.set_zlabel("Z [mm]", fontsize=8)
        ax_s.tick_params(labelsize=7)

        # Row 2: Fine-mesh displacement magnitude heatmap (identical limits/view)
        ax_h = fig.add_subplot(2, ncols, ncols + idx, projection="3d")
        for xf, yf, zf, cf in faces:
            c_face = 0.25 * (cf[:-1, :-1] + cf[1:, :-1] + cf[:-1, 1:] + cf[1:, 1:])
            ax_h.plot_surface(
                xf,
                yf,
                zf,
                facecolors=cmap(norm(c_face)),
                rstride=1,
                cstride=1,
                linewidth=0,
                edgecolor="none",
                antialiased=False,
                shade=False,
            )
        ax_h.set_xlim(*xlim)
        ax_h.set_ylim(*ylim)
        ax_h.set_zlim(*zlim)
        ax_h.set_box_aspect(aspect)
        ax_h.view_init(elev=elev, azim=azim)
        ax_h.set_xlabel("X [mm]", fontsize=8)
        ax_h.set_ylabel("Y [mm]", fontsize=8)
        ax_h.set_zlabel("Z [mm]", fontsize=8)
        ax_h.tick_params(labelsize=7)

    fig.subplots_adjust(left=0.02, right=0.91, top=0.90, bottom=0.05, wspace=0.12, hspace=0.14)
    cax = fig.add_axes([0.93, 0.09, 0.014, 0.36])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, cax=cax, label=r"$\|\mathbf{u}\|$ [mm]")
    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.97)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_anisotropic_bilayer_cond1() -> dict:
    print("=== 1. Anisotropic Bilayer Beam Cond. 1 (Lee et al. 2024 Fig. 8) ===", flush=True)
    angles = [0.0, 15.0, 30.0, 45.0]
    outs = []
    results = {}
    for th in angles:
        cfg = default_config("anisotropic_bilayer")
        cfg.geometry.xmax = 20.0
        cfg.geometry.ymin, cfg.geometry.ymax = -2.5, 2.5
        cfg.geometry.nx, cfg.geometry.ny, cfg.geometry.nz = 12, 2, 2
        cfg.material.mu, cfg.material.kappa = 3e4, 3e8
        cfg.material.eps = 8.854 * 5.0
        cfg.material.zeta1 = 2.0
        cfg.material.fiber_angle_deg = 90.0 - th  # Lee et al. uses a(th) = [sin th, cos th, 0]
        cfg.material.voltage = 8.0
        cfg.network.u_hidden_dims = [16, 16]
        cfg.solver.method = "bfgs"
        cfg.solver.kappa_warmup = 100.0
        cfg.solver.epochs, cfg.solver.lbfgs_steps = 0, 2500

        res = solve_dem(
            build_network(cfg.network, cfg.geometry, seed=42),
            build_trial_function(cfg),
            build_mesh(cfg.geometry),
            cfg,
            verbose=False,
        )
        out = evaluate_solution(res.model, build_trial_function(cfg), cfg, nx=90, ny=24, nz=12, compute_stress=False)
        idx = int(np.argmin(np.linalg.norm(out.coords - np.array([20.0, 0.0, 0.5]), axis=1)))
        uy_tip = float(out.u[idx, 1])
        uz_tip = float(out.u[idx, 2])
        umax = float(np.linalg.norm(out.u, axis=1).max())
        entry = {
            "tip_uy_mm": round(uy_tip, 3),
            "tip_uz_mm": round(uz_tip, 3),
            "max_disp_mm": round(umax, 3),
            "energy": round(res.total_energy_history[-1], 6),
        }
        results[f"theta={int(th)}deg"] = entry
        outs.append((rf"$\theta = {int(th)}^\circ$ ($u_y={uy_tip:.1f}$ mm)", out))
        print(f"  theta={int(th):2d}deg: uy={uy_tip:.2f} mm, uz={uz_tip:.2f} mm, max|u|={umax:.2f} mm", flush=True)

    _plot_cuboid_panel(
        outs,
        ASSETS_DIR / "adem_anisotropic_bilayer.png",
        "Anisotropic Bi-Layer Beam (Lee et al. 2024 Fig. 8: 20×5×1 mm, V = 8 kV)",
        elev=22.0,
        azim=-50.0,
    )
    return results


def run_helical_beam_cond3() -> dict:
    print("=== 2. Helical Anisotropic Beam Cond. 3 (Lee et al. 2024 Fig. 10) ===", flush=True)
    # Angle-graded voltages (Lee et al. p. 13) to avoid self-penetration at low fiber angles
    angle_voltages = [(0.0, 4.5), (15.0, 6.0), (30.0, 7.5), (45.0, 8.5)]
    outs = []
    results = {}
    for th, V in angle_voltages:
        cfg = ExperimentConfig.from_yaml("configs/helical_beam.yaml")
        cfg.material.fiber_angle_deg = 90.0 - th
        cfg.material.voltage = V
        cfg.solver.lbfgs_steps = 2500
        res = solve_dem(
            build_network(cfg.network, cfg.geometry, seed=42),
            build_trial_function(cfg),
            build_mesh(cfg.geometry),
            cfg,
            verbose=False,
        )
        out = evaluate_solution(res.model, build_trial_function(cfg), cfg, nx=120, ny=28, nz=12, compute_stress=False)
        tip = out.u[np.isclose(out.coords[:, 0], 90.0)]
        umax = float(np.linalg.norm(out.u, axis=1).max())
        results[f"theta={int(th)}deg"] = {
            "voltage_kV": V,
            "tip_uy_mm": round(float(tip[:, 1].mean()), 3),
            "tip_uz_mm": round(float(tip[:, 2].mean()), 3),
            "max_disp_mm": round(umax, 3),
            "energy": round(res.total_energy_history[-1], 6),
        }
        outs.append((rf"$\theta = {int(th)}^\circ$, $V={V}$ kV ($\max\|u\|={umax:.1f}$ mm)", out))
        print(f"  theta={int(th):2d}deg (V={V}kV): max|u|={umax:.2f} mm, tip_uy={tip[:,1].mean():.2f} mm", flush=True)

    _plot_cuboid_panel(
        outs,
        ASSETS_DIR / "adem_helical_beam.png",
        "Helical Bending of Anisotropic Thin Beam (Lee et al. 2024 Fig. 10: 90×10×1 mm, Graded V)",
        elev=24.0,
        azim=-58.0,
    )
    return results


def run_membrane_buckling() -> dict:
    print("=== 3. Circular Membrane Buckling (Lee et al. 2024 Fig. 12 / Godaba 2019) ===", flush=True)
    voltages = [2.0, 5.0, 9.0, 12.0, 15.0, 18.0, 20.0]
    center_uz = []
    max_uz = []
    last_out = None
    for V in voltages:
        cfg = ExperimentConfig.from_yaml("configs/circular_membrane_buckling.yaml")
        cfg.material.voltage = V
        cfg.material.body_force = (0.0, -9.4176, 20.0)
        cfg.solver.lbfgs_steps = 2500
        res = solve_dem(
            build_network(cfg.network, cfg.geometry, seed=42),
            build_trial_function(cfg),
            build_mesh(cfg.geometry),
            cfg,
            verbose=False,
        )
        out = evaluate_solution(res.model, build_trial_function(cfg), cfg, nx=36, ny=72, nz=6, compute_stress=False)
        idx = int(np.argmin(np.linalg.norm(out.coords - np.array([0.0, 0.0, 0.0]), axis=1)))
        cz = float(abs(out.u[idx, 2]))
        mz = float(np.abs(out.u[:, 2]).max())
        center_uz.append(round(cz, 3))
        max_uz.append(round(mz, 3))
        last_out = out
        print(f"  V={V:4.1f} kV: |uz(0)|={cz:.3f} mm, max|uz|={mz:.3f} mm", flush=True)

    fig = plt.figure(figsize=(11.5, 4.6), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(voltages, center_uz, "o-", color="#1f77b4", lw=2.2, ms=6, label="DEM (BFGS, VHB 4910)")
    ax1.set_xlabel("Applied Voltage [kV]")
    ax1.set_ylabel(r"Center Out-of-Plane $|u_z(0)|$ [mm]")
    ax1.set_title("Buckling Bifurcation Curve")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    assert last_out is not None
    nx, ny, nz = last_out.grid_shape
    X = last_out.deformed[:, 0].reshape(nx, ny, nz)
    Y = last_out.deformed[:, 1].reshape(nx, ny, nz)
    Z = last_out.deformed[:, 2].reshape(nx, ny, nz)
    C = np.abs(last_out.u[:, 2]).reshape(nx, ny, nz)
    Xw = np.concatenate([X, X[:, :1, :]], axis=1)
    Yw = np.concatenate([Y, Y[:, :1, :]], axis=1)
    Zw = np.concatenate([Z, Z[:, :1, :]], axis=1)
    Cw = np.concatenate([C, C[:, :1, :]], axis=1)
    norm = Normalize(vmin=0.0, vmax=max(float(Cw.max()), 1e-6))
    cmap = plt.get_cmap("turbo")
    c_face = 0.25 * (Cw[:-1, :-1, -1] + Cw[1:, :-1, -1] + Cw[:-1, 1:, -1] + Cw[1:, 1:, -1])
    ax2.plot_surface(
        Xw[:, :, -1], Yw[:, :, -1], Zw[:, :, -1],
        facecolors=cmap(norm(c_face)), rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
    )
    ax2.set_title(f"Buckled Dome at V = 20 kV (|uz| = {center_uz[-1]:.2f} mm)")
    ax2.view_init(elev=28.0, azim=-35.0)
    ax2.set_xlabel("X [mm]")
    ax2.set_ylabel("Y [mm]")
    ax2.set_zlabel("Z [mm]")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "adem_membrane_buckling.png", bbox_inches="tight")
    plt.close(fig)

    return {"voltages_kV": voltages, "center_abs_uz_mm": center_uz, "max_abs_uz_mm": max_uz}


def run_semi_cylindrical_shell() -> dict:
    print("=== 4. Semi-Cylindrical Shell (Lee et al. 2024 Fig. 14 / Kadapa 2020) ===", flush=True)
    voltages = [2.0, 3.0, 4.0, 5.0]
    # Reference FEM values at (0, 20.25, 50) from Kadapa & Hossain (2020) / Lee et al. Fig. 14a
    fem_ref_y50 = {2.0: 20.5, 3.0: 22.3, 4.0: 25.5, 5.0: 27.3}
    curves = {}
    results = {}
    last_out = None
    for V in voltages:
        cfg = default_config("semi_cylindrical_shell")
        cfg.material.voltage = V
        cfg.solver.lbfgs_steps = 2500
        res = solve_dem(
            build_network(cfg.network, cfg.geometry, seed=42),
            build_trial_function(cfg),
            build_mesh(cfg.geometry),
            cfg,
            verbose=False,
        )
        out = evaluate_solution(res.model, build_trial_function(cfg), cfg, nx=4, ny=100, nz=100, compute_stress=False)
        nx, ny, nz = out.grid_shape
        # Outer surface (i=-1), X=0 symmetry plane (j=-1), Z from 0 to 100
        def_g = out.deformed.reshape(nx, ny, nz, 3)
        z_line = def_g[-1, -1, :, 2]
        y_line = def_g[-1, -1, :, 1]
        i50 = int(np.argmin(np.abs(out.coords.reshape(nx, ny, nz, 3)[-1, -1, :, 2] - 50.0)))
        y50 = float(y_line[i50])
        y0 = float(y_line[0])
        curves[V] = (z_line, y_line)
        results[f"V={int(V)}kV"] = {
            "Y_at_Z50_mm": round(y50, 3),
            "fem_ref_Y_at_Z50_mm": fem_ref_y50[V],
            "Y_at_Z0_mm": round(y0, 3),
            "energy": round(res.total_energy_history[-1], 6),
        }
        last_out = out
        print(f"  V={V:.1f} kV: Y(0,20.25,50)={y50:.2f} mm (Kadapa FEM ~{fem_ref_y50[V]} mm), Y(Z=0)={y0:.2f} mm", flush=True)

    fig = plt.figure(figsize=(12.0, 4.8), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    for V, col in zip(voltages, colors, strict=True):
        zl, yl = curves[V]
        ax1.plot(zl, yl, color=col, lw=2.0, label=f"DEM {int(V)} kV")
        ax1.scatter([50.0], [fem_ref_y50[V]], color=col, marker="+", s=90, linewidths=2.2, label=f"FEM [45] {int(V)} kV")
    ax1.axhline(20.25, color="k", ls="--", lw=1.2, label="Undeformed")
    ax1.set_xlabel("Z coordinate [mm]")
    ax1.set_ylabel("Y coordinate [mm]")
    ax1.set_title("Crown Profile at X = 0 (Arruda–Boyce N = 5)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=2, fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    assert last_out is not None
    nx, ny, nz = last_out.grid_shape
    D = last_out.deformed.reshape(nx, ny, nz, 3)[-1]  # outer surface (ny, nz, 3)
    U = last_out.u.reshape(nx, ny, nz, 3)[-1, :, :, 1]  # uy
    norm = Normalize(vmin=float(U.min()), vmax=float(U.max()))
    cmap = plt.get_cmap("turbo")
    # Mirror quarter model across X=0 and Z=0 for full semi-cylinder visualization
    for sx in (1.0, -1.0):
        for sz in (1.0, -1.0):
            Xs = sx * D[:, :, 0]
            Ys = D[:, :, 1]
            Zs = sz * D[:, :, 2]
            c_face = 0.25 * (U[:-1, :-1] + U[1:, :-1] + U[:-1, 1:] + U[1:, 1:])
            ax2.plot_surface(
                Xs, Ys, Zs, facecolors=cmap(norm(c_face)), rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False
            )
    ax2.set_title("Semi-Cylindrical Shell at V = 5 kV ($u_y$)")
    ax2.view_init(elev=18.0, azim=-50.0)
    ax2.set_xlabel("X [mm]")
    ax2.set_ylabel("Y [mm]")
    ax2.set_zlabel("Z [mm]")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "adem_semicyl_shell.png", bbox_inches="tight")
    plt.close(fig)
    return results


def main() -> None:
    report = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "dtype": "float64",
        },
        "anisotropic_bilayer_cond1": run_anisotropic_bilayer_cond1(),
        "helical_beam_cond3": run_helical_beam_cond3(),
        "circular_membrane_buckling": run_membrane_buckling(),
    }
    out = ASSETS_DIR / "adem_benchmarks.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Lee et al. (2024) benchmarks to {out}", flush=True)


if __name__ == "__main__":
    main()
