from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

from dem_electromech.problems.registry import EvaluationOutput
from dem_electromech.solvers.saddle_point import SaddlePointResult

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "figure.dpi": 150,
    }
)


def _plot_structured_surface(
    ax,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    C: np.ndarray | None,
    cmap=None,
    norm=None,
    solid_color: tuple[float, float, float] | None = None,
    lightsource: LightSource | None = None,
) -> None:
    if solid_color is not None:
        ax.plot_surface(
            X,
            Y,
            Z,
            color=solid_color,
            rstride=1,
            cstride=1,
            linewidth=0,
            edgecolor="none",
            antialiased=True,
            shade=True,
            lightsource=lightsource,
        )
    else:
        assert C is not None and cmap is not None and norm is not None
        c_face = 0.25 * (C[:-1, :-1] + C[1:, :-1] + C[:-1, 1:] + C[1:, 1:])
        ax.plot_surface(
            X,
            Y,
            Z,
            facecolors=cmap(norm(c_face)),
            rstride=1,
            cstride=1,
            linewidth=0,
            edgecolor="none",
            antialiased=False,
            shade=False,
        )


def _render_geometry_patches(
    ax,
    Xg: np.ndarray,
    Yg: np.ndarray,
    Zg: np.ndarray,
    Cg: np.ndarray | None,
    kind: str,
    cmap=None,
    norm=None,
    solid_color: tuple[float, float, float] | None = None,
    lightsource: LightSource | None = None,
    z_shadow: float | None = None,
) -> list[np.ndarray]:
    _, ny, _ = Xg.shape
    all_pts: list[np.ndarray] = []

    def _draw(X, Y, Z, C):
        _plot_structured_surface(
            ax, X, Y, Z, C, cmap=cmap, norm=norm, solid_color=solid_color, lightsource=lightsource
        )
        if z_shadow is not None:
            ax.plot_surface(
                X,
                Y,
                np.full_like(Z, z_shadow),
                color=(0.18, 0.22, 0.28),
                alpha=0.12,
                rstride=max(1, X.shape[0] // 12),
                cstride=max(1, X.shape[1] // 12),
                linewidth=0,
                shade=False,
            )

    if kind == "cylinder":
        Xw = np.concatenate([Xg, Xg[:, :1, :]], axis=1)
        Yw = np.concatenate([Yg, Yg[:, :1, :]], axis=1)
        Zw = np.concatenate([Zg, Zg[:, :1, :]], axis=1)
        Cw = np.concatenate([Cg, Cg[:, :1, :]], axis=1) if Cg is not None else None
        for k in (0, -1):
            _draw(Xw[:, :, k], Yw[:, :, k], Zw[:, :, k], Cw[:, :, k] if Cw is not None else None)
        _draw(Xw[-1, :, :], Yw[-1, :, :], Zw[-1, :, :], Cw[-1, :, :] if Cw is not None else None)
        all_pts.append(np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel()], axis=-1))
    elif kind == "tube":
        j_cut = max(2, int(0.75 * ny))
        Xt, Yt, Zt = Xg[:, :j_cut, :], Yg[:, :j_cut, :], Zg[:, :j_cut, :]
        Ct = Cg[:, :j_cut, :] if Cg is not None else None
        for k in (0, -1):
            _draw(Xt[:, :, k], Yt[:, :, k], Zt[:, :, k], Ct[:, :, k] if Ct is not None else None)
        for i in (0, -1):
            _draw(Xt[i, :, :], Yt[i, :, :], Zt[i, :, :], Ct[i, :, :] if Ct is not None else None)
        for j in (0, j_cut - 1):
            _draw(Xt[:, j, :], Yt[:, j, :], Zt[:, j, :], Ct[:, j, :] if Ct is not None else None)
        all_pts.append(np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel()], axis=-1))
    elif kind == "sphere":
        # Open front-upper hemisphere cutaway (5 octants) so hollow interior & wall cross-sections face viewer
        octant_signs = [
            (-1, 1, 1), (-1, -1, 1), (1, -1, 1),
            (-1, 1, -1), (-1, -1, -1), (1, -1, -1), (1, 1, -1),
        ]
        for sx, sy, sz in octant_signs:
            Xs, Ys, Zs = sx * Xg, sy * Yg, sz * Zg
            _draw(Xs[-1, :, :], Ys[-1, :, :], Zs[-1, :, :], Cg[-1, :, :] if Cg is not None else None)
            _draw(Xs[0, :, :], Ys[0, :, :], Zs[0, :, :], Cg[0, :, :] if Cg is not None else None)
            all_pts.append(np.stack([Xs.ravel(), Ys.ravel(), Zs.ravel()], axis=-1))
        # Exposed wall cross-sections on the (+x, +y, +z) cutaway planes: z=0, y=0, x=0
        _draw(Xg[:, -1, :], Yg[:, -1, :], Zg[:, -1, :], Cg[:, -1, :] if Cg is not None else None)
        _draw(Xg[:, :, 0], Yg[:, :, 0], Zg[:, :, 0], Cg[:, :, 0] if Cg is not None else None)
        _draw(Xg[:, :, -1], Yg[:, :, -1], Zg[:, :, -1], Cg[:, :, -1] if Cg is not None else None)
    elif kind == "plate_with_hole":
        for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
            Xs, Ys = sx * Xg, sy * Yg
            for k in (0, -1):
                _draw(Xs[:, :, k], Ys[:, :, k], Zg[:, :, k], Cg[:, :, k] if Cg is not None else None)
            for i in (0, -1):
                _draw(Xs[i, :, :], Ys[i, :, :], Zg[i, :, :], Cg[i, :, :] if Cg is not None else None)
            all_pts.append(np.stack([Xs.ravel(), Ys.ravel(), Zg.ravel()], axis=-1))
    else:
        for i in (0, -1):
            _draw(Xg[i, :, :], Yg[i, :, :], Zg[i, :, :], Cg[i, :, :] if Cg is not None else None)
        for j in (0, -1):
            _draw(Xg[:, j, :], Yg[:, j, :], Zg[:, j, :], Cg[:, j, :] if Cg is not None else None)
        for k in (0, -1):
            _draw(Xg[:, :, k], Yg[:, :, k], Zg[:, :, k], Cg[:, :, k] if Cg is not None else None)
        all_pts.append(np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel()], axis=-1))

    return all_pts


def plot_deformed_3d(
    eval_out: EvaluationOutput,
    color_field: str = "uz",
    title: str = "Deformed Configuration",
    save_path: str | Path | None = None,
    elev: float = 20.0,
    azim: float = -45.0,
    cmap_name: str = "jet",
    is_cylinder: bool = False,
    geom_kind: str | None = None,
    include_studio_solid: bool = True,
) -> None:
    kind = geom_kind or ("cylinder" if is_cylinder else "cuboid")
    X_def = eval_out.deformed
    if color_field == "uz":
        c, clabel = eval_out.u[:, 2], r"Displacement $u_z$"
    elif color_field == "umag":
        c, clabel = np.linalg.norm(eval_out.u, axis=1), r"Displacement Magnitude $\|\mathbf{u}\|$"
    elif color_field == "phi":
        c, clabel = eval_out.phi, r"Electric Potential $\phi$"
    elif color_field == "von_mises":
        c, clabel = eval_out.von_mises, r"Von Mises Stress $\sigma_{\mathrm{vM}}$"
    else:
        raise ValueError(f"Unknown color_field: {color_field!r}")

    nx, ny, nz = eval_out.grid_shape
    Xg = X_def[:, 0].reshape(nx, ny, nz)
    Yg = X_def[:, 1].reshape(nx, ny, nz)
    Zg = X_def[:, 2].reshape(nx, ny, nz)
    Cg = c.reshape(nx, ny, nz)

    cmap = plt.get_cmap(cmap_name)
    vmin, vmax = float(c.min()), float(c.max())
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    ls = LightSource(azdeg=315, altdeg=45)

    # Compute shadow floor plane slightly below deformed solid
    z_min_all = float(Zg.min()) if kind != "sphere" else -float(np.abs(Zg).max())
    z_max_all = float(Zg.max()) if kind != "sphere" else float(np.abs(Zg).max())
    z_span = max(z_max_all - z_min_all, 0.2)
    z_shadow = z_min_all - 0.14 * z_span

    if include_studio_solid:
        fig = plt.figure(figsize=(14.5, 5.6))
        ax_solid = fig.add_subplot(121, projection="3d")
        ax_heat = fig.add_subplot(122, projection="3d")

        all_pts = _render_geometry_patches(
            ax_solid,
            Xg,
            Yg,
            Zg,
            None,
            kind,
            solid_color=(0.38, 0.54, 0.72),
            lightsource=ls,
            z_shadow=z_shadow,
        )
        # Draw subtle undeformed reference wireframe so deformation stands out clearly
        X0 = eval_out.coords[:, 0].reshape(nx, ny, nz)
        Y0 = eval_out.coords[:, 1].reshape(nx, ny, nz)
        Z0 = eval_out.coords[:, 2].reshape(nx, ny, nz)
        if kind == "cuboid":
            for j in (0, -1):
                for k in (0, -1):
                    ax_solid.plot(X0[:, j, k], Y0[:, j, k], Z0[:, j, k], "k--", lw=0.7, alpha=0.35)
            for i in (0, -1):
                for k in (0, -1):
                    ax_solid.plot(X0[i, :, k], Y0[i, :, k], Z0[i, :, k], "k--", lw=0.7, alpha=0.35)
            for i in (0, -1):
                for j in (0, -1):
                    ax_solid.plot(X0[i, j, :], Y0[i, j, :], Z0[i, j, :], "k--", lw=0.7, alpha=0.35)
        elif kind == "tube":
            j_cut = max(2, int(0.75 * ny))
            for k in (0, -1):
                ax_solid.plot(X0[-1, :j_cut, k], Y0[-1, :j_cut, k], Z0[-1, :j_cut, k], "k--", lw=1.0, alpha=0.55)
                ax_solid.plot(X0[0, :j_cut, k], Y0[0, :j_cut, k], Z0[0, :j_cut, k], "k--", lw=0.8, alpha=0.45)
            for j in (0, j_cut - 1):
                ax_solid.plot(X0[-1, j, :], Y0[-1, j, :], Z0[-1, j, :], "k--", lw=1.0, alpha=0.55)
        elif kind == "sphere":
            # Undeformed outer sphere reference arcs in the open cutaway quadrant
            ax_solid.plot(X0[-1, -1, :], Y0[-1, -1, :], Z0[-1, -1, :], "k--", lw=1.1, alpha=0.6)
            ax_solid.plot(X0[-1, :, 0], Y0[-1, :, 0], Z0[-1, :, 0], "k--", lw=1.1, alpha=0.6)
            ax_solid.plot(X0[-1, :, -1], Y0[-1, :, -1], Z0[-1, :, -1], "k--", lw=1.1, alpha=0.6)

        _render_geometry_patches(ax_heat, Xg, Yg, Zg, Cg, kind, cmap=cmap, norm=norm)

        pts_cat = np.concatenate(all_pts, axis=0)
        spans = np.ptp(pts_cat, axis=0)
        spans = np.maximum(spans, 0.18 * spans.max())

        for ax, sub in [
            (ax_solid, "Deformed Solid (Studio Shaded + Shadow)"),
            (ax_heat, f"Field Map ({clabel})"),
        ]:
            ax.set_xlabel("X", labelpad=6)
            ax.set_ylabel("Y", labelpad=6)
            ax.set_zlabel("Z", labelpad=6)
            ax.set_title(sub, fontsize=11, pad=8)
            ax.set_box_aspect(spans)
            ax.view_init(elev=elev, azim=azim)
            ax.grid(True, linestyle="-.", linewidth=0.3, alpha=0.35)

        ax_solid.set_zlim(z_shadow, z_max_all + 0.05 * z_span)
        mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array(c)
        cbar = fig.colorbar(mappable, ax=ax_heat, shrink=0.72, pad=0.08)
        cbar.set_label(clabel)
        fig.suptitle(title, fontsize=13, y=0.99)
    else:
        fig = plt.figure(figsize=(9.5, 5.5))
        ax_heat = fig.add_subplot(111, projection="3d")
        all_pts = _render_geometry_patches(ax_heat, Xg, Yg, Zg, Cg, kind, cmap=cmap, norm=norm)
        pts_cat = np.concatenate(all_pts, axis=0)
        spans = np.ptp(pts_cat, axis=0)
        spans = np.maximum(spans, 0.15 * spans.max())
        ax_heat.set_xlabel("X", labelpad=8)
        ax_heat.set_ylabel("Y", labelpad=8)
        ax_heat.set_zlabel("Z", labelpad=8)
        ax_heat.set_title(title, pad=10)
        ax_heat.set_box_aspect(spans)
        ax_heat.view_init(elev=elev, azim=azim)
        ax_heat.grid(True, linestyle="-.", linewidth=0.3, alpha=0.4)
        mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array(c)
        cbar = fig.colorbar(mappable, ax=ax_heat, shrink=0.72, pad=0.08)
        cbar.set_label(clabel)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_morphing_panel(
    eval_outs: list[tuple[str, EvaluationOutput]],
    title: str = "Anisotropic Fiber-Angle Morphing (Bending to Helical Twisting)",
    save_path: str | Path | None = None,
    elev: float = 20.0,
    azim: float = -42.0,
) -> None:
    n = len(eval_outs)
    fig = plt.figure(figsize=(4.8 * n, 4.4))
    cmap = plt.get_cmap("jet")

    for idx, (subtitle, ev) in enumerate(eval_outs, start=1):
        ax = fig.add_subplot(1, n, idx, projection="3d")
        nx, ny, nz = ev.grid_shape
        Xg = ev.deformed[:, 0].reshape(nx, ny, nz)
        Yg = ev.deformed[:, 1].reshape(nx, ny, nz)
        Zg = ev.deformed[:, 2].reshape(nx, ny, nz)
        c = ev.u[:, 2]
        Cg = c.reshape(nx, ny, nz)
        vmin, vmax = float(c.min()), float(c.max())
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

        for i in (0, -1):
            _plot_structured_surface(ax, Xg[i, :, :], Yg[i, :, :], Zg[i, :, :], Cg[i, :, :], cmap, norm)
        for j in (0, -1):
            _plot_structured_surface(ax, Xg[:, j, :], Yg[:, j, :], Zg[:, j, :], Cg[:, j, :], cmap, norm)
        for k in (0, -1):
            _plot_structured_surface(ax, Xg[:, :, k], Yg[:, :, k], Zg[:, :, k], Cg[:, :, k], cmap, norm)

        spans = np.ptp(ev.deformed, axis=0)
        spans = np.maximum(spans, 0.15 * spans.max())
        ax.set_box_aspect(spans)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(subtitle, fontsize=11)

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_energy_convergence(
    result: SaddlePointResult,
    title: str = "Saddle-Point Energy Convergence",
    save_path: str | Path | None = None,
) -> None:
    iters = np.arange(1, len(result.total_energy_history) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(iters, result.total_energy_history, label=r"Total $\Pi / (\mu V)$", lw=2.0)
    ax.plot(iters, result.mech_energy_history, label=r"Mechanical $\Pi_{\mathrm{mech}}$", ls="--")
    ax.plot(iters, result.elec_energy_history, label=r"Electrostatic $\Pi_{\mathrm{elec}}$", ls=":")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized Energy")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_voltage_stretch_curve(
    curves: list[dict],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str | Path | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for item in curves:
        kind = item.get("kind", "line")
        if kind == "scatter":
            ax.scatter(
                item["x"],
                item["y"],
                label=item["label"],
                marker=item.get("marker", "o"),
                color=item.get("color"),
                s=item.get("s", 45),
                zorder=5,
            )
        else:
            ax.plot(
                item["x"],
                item["y"],
                label=item["label"],
                linestyle=item.get("ls", "-"),
                color=item.get("color"),
                lw=item.get("lw", 2.0),
            )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bar(
    labels: list[str],
    errors_pct: list[float],
    times_sec: list[float],
    title: str,
    save_path: str | Path | None = None,
) -> None:
    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    bars1 = ax1.bar(x, errors_pct, color="#2563eb", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Relative Stretch Error (%)")
    ax1.set_title("Accuracy (Lower is Better)")
    ax1.grid(True, axis="y", alpha=0.3)
    for b, val in zip(bars1, errors_pct, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, val, f"{val:.2f}%", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(x, times_sec, color="#059669", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("Wall-Clock Time (s)")
    ax2.set_title("Runtime (Lower is Better)")
    ax2.grid(True, axis="y", alpha=0.3)
    for b, val in zip(bars2, times_sec, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, val, f"{val:.2f}s", ha="center", va="bottom", fontsize=9)

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
