from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize as sopt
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
class SaddlePointResult:

    model: CoupledDEMNet
    total_energy_history: list[float] = field(default_factory=list)
    mech_energy_history: list[float] = field(default_factory=list)
    elec_energy_history: list[float] = field(default_factory=list)
    grad_norm_history: list[float] = field(default_factory=list)
    converged: bool = False
    wall_time_sec: float = 0.0
    device: str = "cpu"
    dtype: str = "float32"
    final_grad_norm_u: float = 0.0
    final_grad_norm_phi: float = 0.0


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    kind: str,
    total_iters: int,
    min_lr_factor: float,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if kind == "none" or total_iters <= 1:
        return None
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_iters,
            eta_min=optimizer.param_groups[0]["lr"] * min_lr_factor,
        )
    if kind == "linear":
        return torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=min_lr_factor,
            total_iters=total_iters,
        )
    if kind == "exponential":
        gamma = min_lr_factor ** (1.0 / max(total_iters, 1))
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    raise ValueError(f"Unknown scheduler: {kind!r}")


def _set_requires_grad(params: list[torch.nn.Parameter], flag: bool) -> None:
    for p in params:
        p.requires_grad_(flag)


def _compute_total_energy(
    model: CoupledDEMNet,
    trial: TrialFunction,
    mesh: QuadratureMesh,
    cfg: ExperimentConfig,
    params: torch.Tensor | None = None,
    voltage: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = mesh.points.detach().clone().requires_grad_(True)
    u_raw, phi_raw = model(x, params=params)
    v_val = cfg.material.voltage if voltage is None else voltage
    u, phi = trial.apply(x, u_raw, phi_raw, voltage=v_val)

    kin = compute_kinematics(x, u, phi=phi if cfg.material.eps > 0 else None, create_graph=True)
    psi_mech, psi_elec = compute_energy_densities(kin, cfg.material, u=u)

    scale = cfg.material.mu * max(mesh.total_volume, 1e-12)
    mech_energy = torch.sum(psi_mech * mesh.weights) / scale
    elec_energy = torch.sum(psi_elec * mesh.weights) / scale
    total_energy = mech_energy + elec_energy
    return total_energy, mech_energy, elec_energy


def solve_dem(
    model: CoupledDEMNet,
    trial: TrialFunction,
    mesh: QuadratureMesh,
    cfg: ExperimentConfig,
    verbose: bool = True,
) -> SaddlePointResult:
    sol = cfg.solver
    dtype = resolve_dtype(sol.dtype)
    device = resolve_device(sol.device, dtype)

    torch.manual_seed(sol.seed)
    model = model.to(device=device, dtype=dtype)
    mesh = mesh.to(device=device, dtype=dtype)

    u_params = list(model.u_parameters())
    phi_params = list(model.phi_parameters())
    has_elec = cfg.material.eps > 0 and cfg.material.voltage != 0.0

    result = SaddlePointResult(model=model, device=str(device), dtype=sol.dtype)
    t0 = time.perf_counter()

    if sol.method == "sgda_adam":
        opt_u = torch.optim.Adam(u_params, lr=sol.lr_u)
        opt_phi = torch.optim.Adam(phi_params, lr=sol.lr_phi)
        sched_u = _build_scheduler(opt_u, sol.scheduler, sol.epochs, sol.min_lr_factor)
        sched_phi = _build_scheduler(opt_phi, sol.scheduler, sol.epochs, sol.min_lr_factor)

        for epoch in range(1, sol.epochs + 1):
            opt_u.zero_grad()
            opt_phi.zero_grad()
            total_e, mech_e, elec_e = _compute_total_energy(model, trial, mesh, cfg)
            total_e.backward()

            # Negate gradients for phi parameters -> gradient ascent (max_phi)
            if has_elec:
                for p in phi_params:
                    if p.grad is not None:
                        p.grad.mul_(-1.0)
            if sol.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(u_params, sol.grad_clip)
                if has_elec:
                    torch.nn.utils.clip_grad_norm_(phi_params, sol.grad_clip)

            opt_u.step()
            if has_elec:
                opt_phi.step()
            if sched_u is not None:
                sched_u.step()
            if sched_phi is not None and has_elec:
                sched_phi.step()

            result.total_energy_history.append(float(total_e.item()))
            result.mech_energy_history.append(float(mech_e.item()))
            result.elec_energy_history.append(float(elec_e.item()))
            if verbose and (epoch == 1 or epoch % sol.log_every == 0 or epoch == sol.epochs):
                print(
                    f"[SGDA-Adam] Epoch {epoch:4d}/{sol.epochs} | "
                    f"Pi={total_e.item():+.6e} (Mech={mech_e.item():+.6e}, Elec={elec_e.item():+.6e})"
                )

    elif sol.method in ("alternating_adam", "hybrid_adam_lbfgs"):
        opt_u = torch.optim.Adam(u_params, lr=sol.lr_u)
        opt_phi = torch.optim.Adam(phi_params, lr=sol.lr_phi)
        sched_u = _build_scheduler(opt_u, sol.scheduler, sol.epochs, sol.min_lr_factor)
        sched_phi = _build_scheduler(
            opt_phi, sol.scheduler, sol.epochs * max(sol.phi_steps_per_u, 1), sol.min_lr_factor
        )

        for epoch in range(1, sol.epochs + 1):
            # Inner maximization steps on electric potential phi
            if has_elec:
                _set_requires_grad(u_params, False)
                _set_requires_grad(phi_params, True)
                for _ in range(sol.phi_steps_per_u):
                    opt_phi.zero_grad()
                    total_e, _, _ = _compute_total_energy(model, trial, mesh, cfg)
                    (-total_e).backward()
                    if sol.grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(phi_params, sol.grad_clip)
                    opt_phi.step()
                    if sched_phi is not None:
                        sched_phi.step()

            # Outer minimization step on displacement u
            _set_requires_grad(u_params, True)
            _set_requires_grad(phi_params, False)
            opt_u.zero_grad()
            total_e, mech_e, elec_e = _compute_total_energy(model, trial, mesh, cfg)
            total_e.backward()
            if sol.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(u_params, sol.grad_clip)
            opt_u.step()
            if sched_u is not None:
                sched_u.step()

            result.total_energy_history.append(float(total_e.item()))
            result.mech_energy_history.append(float(mech_e.item()))
            result.elec_energy_history.append(float(elec_e.item()))
            if verbose and (epoch == 1 or epoch % sol.log_every == 0 or epoch == sol.epochs):
                print(
                    f"[Alt-Adam] Epoch {epoch:4d}/{sol.epochs} | "
                    f"Pi={total_e.item():+.6e} (Mech={mech_e.item():+.6e}, Elec={elec_e.item():+.6e})"
                )

        _set_requires_grad(phi_params, True)

        if sol.method == "hybrid_adam_lbfgs" and sol.lbfgs_steps > 0:
            # Staged Strong-Wolfe L-BFGS polish on displacement u with strict convergence monitoring
            _set_requires_grad(phi_params, False)
            stage_iters = min(1000, sol.lbfgs_steps)
            n_stages = max(1, (sol.lbfgs_steps + stage_iters - 1) // stage_iters)
            prev_stage_e = float("inf")

            for stage in range(1, n_stages + 1):
                opt_lbfgs = torch.optim.LBFGS(
                    u_params,
                    lr=sol.lbfgs_lr,
                    max_iter=stage_iters,
                    history_size=100,
                    tolerance_grad=1e-12,
                    tolerance_change=1e-15,
                    line_search_fn="strong_wolfe",
                )

                def closure(opt: torch.optim.Optimizer = opt_lbfgs) -> torch.Tensor:
                    opt.zero_grad()
                    total_e, mech_e, elec_e = _compute_total_energy(model, trial, mesh, cfg)
                    total_e.backward()
                    gnorm = sum(
                        float(p.grad.norm().item() ** 2) for p in u_params if p.grad is not None
                    ) ** 0.5
                    result.total_energy_history.append(float(total_e.item()))
                    result.mech_energy_history.append(float(mech_e.item()))
                    result.elec_energy_history.append(float(elec_e.item()))
                    result.grad_norm_history.append(gnorm)
                    return total_e

                opt_lbfgs.step(closure)
                curr_e = result.total_energy_history[-1]
                curr_g = result.grad_norm_history[-1]
                rel_de = abs(curr_e - prev_stage_e) / max(abs(curr_e), 1e-12)
                if verbose:
                    print(
                        f"[Hybrid-LBFGS Stage {stage}/{n_stages}] Pi={curr_e:+.7e} "
                        f"| rel_dPi={rel_de:.2e} | |g|={curr_g:.2e}"
                    )
                if stage >= 2 and rel_de < 1e-8 and curr_g < 1e-4:
                    result.converged = True
                    break
                prev_stage_e = curr_e

            _set_requires_grad(phi_params, True)

    elif sol.method == "lbfgs_flip":
        # Saddle-point L-BFGS with genuine curvature-history restarts (fresh optimizer per restart)
        n_restarts = max(1, sol.epochs // 120)
        iters_per_restart = max(60, sol.epochs // n_restarts)

        for _ in range(n_restarts):
            opt = torch.optim.LBFGS(
                list(model.parameters()),
                lr=sol.lr_u,
                max_iter=iters_per_restart,
                history_size=50,
            )

            def closure(o: torch.optim.Optimizer = opt) -> torch.Tensor:
                o.zero_grad()
                total_e, mech_e, elec_e = _compute_total_energy(model, trial, mesh, cfg)
                total_e.backward()
                if has_elec:
                    for p in phi_params:
                        if p.grad is not None:
                            p.grad.mul_(-1.0)
                result.total_energy_history.append(float(total_e.item()))
                result.mech_energy_history.append(float(mech_e.item()))
                result.elec_energy_history.append(float(elec_e.item()))
                return total_e

            opt.step(closure)
        if verbose and result.total_energy_history:
            print(
                f"[LBFGS-Flip] Iters={len(result.total_energy_history)} | "
                f"Final Pi={result.total_energy_history[-1]:+.6e}"
            )
    elif sol.method == "bfgs":
        # Full-memory BFGS on displacement u (exact inverse-Hessian approximation for
        # ill-conditioned near-incompressible thin structures where L-BFGS stalls).
        with torch.no_grad():
            for p in phi_params:
                p.zero_()
            if model.net_u is not None:
                last_lin = [m for m in model.net_u.modules() if isinstance(m, torch.nn.Linear)][-1]
                last_lin.weight.mul_(1e-3)
                if last_lin.bias is not None:
                    last_lin.bias.zero_()
        _set_requires_grad(phi_params, False)

        def _unpack(vec: np.ndarray) -> None:
            idx = 0
            with torch.no_grad():
                for p in u_params:
                    n = p.numel()
                    p.copy_(
                        torch.from_numpy(vec[idx : idx + n])
                        .to(device=device, dtype=dtype)
                        .view_as(p)
                    )
                    idx += n

        def _pack() -> np.ndarray:
            return np.concatenate(
                [p.detach().cpu().numpy().astype(np.float64).ravel() for p in u_params]
            )

        def _fun_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
            _unpack(vec)
            for p in u_params:
                if p.grad is not None:
                    p.grad.zero_()
            total_e, mech_e, elec_e = _compute_total_energy(model, trial, mesh, cfg)
            total_e.backward()
            g = np.concatenate(
                [p.grad.detach().cpu().numpy().astype(np.float64).ravel() for p in u_params]
            )
            result.total_energy_history.append(float(total_e.item()))
            result.mech_energy_history.append(float(mech_e.item()))
            result.elec_energy_history.append(float(elec_e.item()))
            result.grad_norm_history.append(float(np.linalg.norm(g)))
            return float(total_e.item()), g

        max_it = sol.lbfgs_steps if sol.lbfgs_steps > 0 else max(sol.epochs, 1000)
        kappa_target = cfg.material.kappa
        stages = [(None, max_it)]
        if sol.kappa_warmup > 0 and sol.kappa_warmup * cfg.material.mu < kappa_target:
            warm_it = max_it // 4
            stages = [(sol.kappa_warmup * cfg.material.mu, warm_it), (None, max_it - warm_it)]
        x_cur = _pack()
        for kappa_stage, n_it in stages:
            cfg.material.kappa = kappa_stage if kappa_stage is not None else kappa_target
            res = sopt.minimize(
                _fun_and_grad,
                x_cur,
                method="BFGS",
                jac=True,
                options={"gtol": 1e-8, "maxiter": n_it},
            )
            x_cur = res.x
        cfg.material.kappa = kappa_target
        _unpack(res.x)
        result.converged = bool(res.success or np.linalg.norm(res.jac) < 1e-1)
        _set_requires_grad(phi_params, True)
        if verbose:
            print(
                f"[BFGS] Iters={res.nit} | Final Pi={res.fun:+.7e} | "
                f"|g_u|={np.linalg.norm(res.jac):.2e}"
            )
    else:
        raise ValueError(f"Unknown solver method: {sol.method!r}")

    # Explicit joint stationarity check: evaluate both ||grad_u Pi|| and ||grad_phi Pi||
    _set_requires_grad(u_params, True)
    _set_requires_grad(phi_params, True)
    model.zero_grad()
    final_e, _, _ = _compute_total_energy(model, trial, mesh, cfg)
    final_e.backward()
    result.final_grad_norm_u = (
        sum(float(p.grad.norm().item() ** 2) for p in u_params if p.grad is not None) ** 0.5
    )
    result.final_grad_norm_phi = (
        sum(float(p.grad.norm().item() ** 2) for p in phi_params if p.grad is not None) ** 0.5
        if has_elec
        else 0.0
    )
    model.zero_grad()

    result.wall_time_sec = time.perf_counter() - t0
    return result
