from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from dem_electromech.config import (
    ExperimentConfig,
    resolve_device,
    resolve_dtype,
)
from dem_electromech.constitutive.energy import compute_energy_densities
from dem_electromech.constitutive.kinematics import compute_kinematics
from dem_electromech.geometry.mesh import QuadratureMesh
from dem_electromech.models.networks import CoupledDEMNet
from dem_electromech.models.trial_functions import TrialFunction


@dataclass
class ParametricDEMResult:

    model: CoupledDEMNet
    v_min: float
    v_max: float
    loss_history: list[float] = field(default_factory=list)
    wall_time_sec: float = 0.0


def train_parametric_dem(
    model: CoupledDEMNet,
    trial: TrialFunction,
    mesh: QuadratureMesh,
    cfg: ExperimentConfig,
    v_min: float,
    v_max: float,
    n_voltages_per_step: int = 8,
    verbose: bool = True,
) -> ParametricDEMResult:
    assert model.param_dim == 1, "Parametric DEM requires NetworkConfig(param_dim=1)."
    sol = cfg.solver
    dtype = resolve_dtype(sol.dtype)
    device = resolve_device(sol.device, dtype)

    torch.manual_seed(sol.seed)
    model = model.to(device=device, dtype=dtype)
    mesh = mesh.to(device=device, dtype=dtype)

    u_params = list(model.u_parameters())
    phi_params = list(model.phi_parameters())
    opt_u = torch.optim.Adam(u_params, lr=sol.lr_u)
    opt_phi = torch.optim.Adam(phi_params, lr=sol.lr_phi)
    sched_u = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_u, T_max=sol.epochs, eta_min=sol.lr_u * sol.min_lr_factor
    )
    sched_phi = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_phi, T_max=sol.epochs, eta_min=sol.lr_phi * sol.min_lr_factor
    )

    scale = cfg.material.mu * max(mesh.total_volume, 1e-12)
    res = ParametricDEMResult(model=model, v_min=v_min, v_max=v_max)
    t0 = time.perf_counter()

    # Fixed collocation voltages + stochastic jitter each epoch for smooth generalization
    base_grid = torch.linspace(v_min, v_max, n_voltages_per_step, device=device, dtype=dtype)
    step_width = (v_max - v_min) / max(n_voltages_per_step - 1, 1)

    for epoch in range(1, sol.epochs + 1):
        jitter = (torch.rand_like(base_grid) - 0.5) * 0.5 * step_width
        voltages = torch.clamp(base_grid + jitter, min=v_min, max=v_max)

        opt_u.zero_grad()
        opt_phi.zero_grad()

        total_batch_energy = torch.tensor(0.0, device=device, dtype=dtype)
        for v_scalar in voltages:
            v_norm = 2.0 * (v_scalar - v_min) / max(v_max - v_min, 1e-12) - 1.0
            x = mesh.points.detach().clone().requires_grad_(True)
            v_col = torch.full((x.shape[0], 1), float(v_norm.item()), device=device, dtype=dtype)
            u_raw, phi_raw = model(x, params=v_col)
            u, phi = trial.apply(x, u_raw, phi_raw, voltage=v_scalar)
            kin = compute_kinematics(x, u, phi=phi, create_graph=True)
            psi_mech, psi_elec = compute_energy_densities(kin, cfg.material, u=u)
            energy = torch.sum((psi_mech + psi_elec) * mesh.weights) / scale
            total_batch_energy = total_batch_energy + energy / len(voltages)

        total_batch_energy.backward()
        for p in phi_params:
            if p.grad is not None:
                p.grad.mul_(-1.0)
        if sol.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(u_params, sol.grad_clip)
            torch.nn.utils.clip_grad_norm_(phi_params, sol.grad_clip)

        opt_u.step()
        opt_phi.step()
        sched_u.step()
        sched_phi.step()

        res.loss_history.append(float(total_batch_energy.item()))
        if verbose and (epoch == 1 or epoch % sol.log_every == 0 or epoch == sol.epochs):
            print(
                f"[Parametric-DEM] Epoch {epoch:4d}/{sol.epochs} | "
                f"Mean Pi={total_batch_energy.item():+.6e}"
            )

    # Second-order staged Strong-Wolfe L-BFGS polish on displacement parameters u
    if sol.lbfgs_steps > 0:
        # Dense collocation grid with extra resolution through the nonlinear Gent knee
        fixed_voltages = torch.unique(
            torch.cat(
                [
                    torch.linspace(v_min, v_max, max(n_voltages_per_step, 17), device=device, dtype=dtype),
                    torch.linspace(0.55 * v_max, 0.95 * v_max, 9, device=device, dtype=dtype),
                ]
            )
        )
        for p in phi_params:
            p.requires_grad_(False)
        stage_iters = min(800, sol.lbfgs_steps)
        n_stages = max(1, (sol.lbfgs_steps + stage_iters - 1) // stage_iters)
        prev_e = float("inf")

        for stage in range(1, n_stages + 1):
            opt_lbfgs = torch.optim.LBFGS(
                u_params,
                lr=1.0,
                max_iter=stage_iters,
                history_size=100,
                tolerance_grad=1e-12,
                tolerance_change=1e-15,
                line_search_fn="strong_wolfe",
            )

            def closure(opt: torch.optim.Optimizer = opt_lbfgs) -> torch.Tensor:
                opt.zero_grad()
                total_e = torch.tensor(0.0, device=device, dtype=dtype)
                for v_scalar in fixed_voltages:
                    v_norm = 2.0 * (v_scalar - v_min) / max(v_max - v_min, 1e-12) - 1.0
                    v_scale = (v_scalar / max(v_max, 1e-12)) ** 2
                    x = mesh.points.detach().clone().requires_grad_(True)
                    v_col = torch.full((x.shape[0], 1), float(v_norm.item()), device=device, dtype=dtype)
                    u_raw, phi_raw = model(x, params=v_col)
                    u, phi = trial.apply(x, v_scale * u_raw, phi_raw, voltage=v_scalar)
                    kin = compute_kinematics(x, u, phi=phi, create_graph=True)
                    psi_mech, psi_elec = compute_energy_densities(kin, cfg.material, u=u)
                    energy = torch.sum((psi_mech + psi_elec) * mesh.weights) / scale
                    total_e = total_e + energy / len(fixed_voltages)
                total_e.backward()
                res.loss_history.append(float(total_e.item()))
                return total_e

            opt_lbfgs.step(closure)
            curr_e = res.loss_history[-1]
            rel_de = abs(curr_e - prev_e) / max(abs(curr_e), 1e-12)
            if verbose:
                print(f"[Parametric-LBFGS Stage {stage}/{n_stages}] Mean Pi={curr_e:+.7e} | rel_dPi={rel_de:.2e}")
            if stage >= 2 and rel_de < 1e-7:
                break
            prev_e = curr_e

        for p in phi_params:
            p.requires_grad_(True)

    res.wall_time_sec = time.perf_counter() - t0
    return res


@torch.no_grad()
def predict_parametric_stretch(
    result: ParametricDEMResult,
    trial: TrialFunction,
    voltages: np.ndarray,
    geom_bounds: tuple[float, float, float, float, float, float],
    axis: int = 0,
) -> tuple[np.ndarray, float]:
    model = result.model
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    xmin, xmax, ymin, ymax, zmin, zmax = geom_bounds
    lx, ly, lz = xmax - xmin, ymax - ymin, zmax - zmin

    # Evaluate at the far corner/face where u_axis / L_axis = lambda - 1
    probe = torch.tensor(
        [[xmax, ymax, zmax], [xmax, 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)]],
        device=device,
        dtype=dtype,
    )
    t0 = time.perf_counter()
    stretches = []
    span = [lx, ly, lz][axis]
    for v in voltages:
        v_norm = 2.0 * (v - result.v_min) / max(result.v_max - result.v_min, 1e-12) - 1.0
        v_scale = (v / max(result.v_max, 1e-12)) ** 2
        v_col = torch.full((probe.shape[0], 1), float(v_norm), device=device, dtype=dtype)
        u_raw, phi_raw = model(probe, params=v_col)
        u, _ = trial.apply(probe, v_scale * u_raw, phi_raw, voltage=float(v))
        lam = 1.0 + float(u[0, axis].item()) / span
        stretches.append(lam)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(stretches, dtype=np.float64), elapsed_ms
