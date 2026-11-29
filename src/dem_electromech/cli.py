from __future__ import annotations

import argparse
from pathlib import Path

from dem_electromech.config import ExperimentConfig
from dem_electromech.geometry.mesh import build_mesh
from dem_electromech.models.networks import build_network
from dem_electromech.problems.registry import (
    build_trial_function,
    default_config,
    evaluate_solution,
    list_problems,
)
from dem_electromech.solvers.saddle_point import solve_dem
from dem_electromech.visualization.plots import plot_deformed_3d, plot_energy_convergence


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Deep Energy Method (DEM) for 3D Coupled Electromechanics"
    )
    parser.add_argument(
        "--problem",
        choices=list_problems(),
        default="uniform_cube",
        help="Benchmark problem name (ignored if --config is given).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument("--voltage", type=float, default=None, help="Override applied voltage.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--arch", choices=["dual", "shared"], default=None)
    parser.add_argument(
        "--solver",
        choices=["sgda_adam", "alternating_adam", "lbfgs_flip", "hybrid_adam_lbfgs"],
        default=None,
    )
    parser.add_argument(
        "--quadrature",
        choices=["gauss2", "gauss3", "trapezoidal", "simpson"],
        default=None,
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)

    cfg = ExperimentConfig.from_yaml(args.config) if args.config else default_config(args.problem)
    if args.voltage is not None:
        cfg.material.voltage = args.voltage
    if args.epochs is not None:
        cfg.solver.epochs = args.epochs
    if args.arch is not None:
        cfg.network.architecture = args.arch
    if args.solver is not None:
        cfg.solver.method = args.solver
    if args.quadrature is not None:
        cfg.geometry.quadrature = args.quadrature

    mesh = build_mesh(cfg.geometry)
    model = build_network(cfg.network, cfg.geometry, seed=cfg.solver.seed)
    trial = build_trial_function(cfg)

    print(
        f"Running problem={cfg.problem} | arch={cfg.network.architecture} | "
        f"solver={cfg.solver.method} | quad={cfg.geometry.quadrature} ({mesh.num_points} pts)"
    )
    result = solve_dem(model, trial, mesh, cfg, verbose=True)
    eval_out = evaluate_solution(result.model, trial, cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_deformed_3d(
        eval_out,
        color_field="phi" if cfg.material.eps > 0 else "uz",
        title=f"{cfg.problem} (V={cfg.material.voltage})",
        save_path=args.out_dir / f"{cfg.problem}_deformed.png",
        is_cylinder=(cfg.geometry.kind == "cylinder"),
    )
    plot_energy_convergence(
        result,
        title=f"{cfg.problem} Energy Convergence",
        save_path=args.out_dir / f"{cfg.problem}_convergence.png",
    )
    max_u = float((eval_out.u**2).sum(axis=1).max() ** 0.5)
    print(
        f"Done in {result.wall_time_sec:.2f}s | max ||u|| = {max_u:.5f} | "
        f"mean J = {eval_out.jacobian.mean():.5f} | saved plots to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
