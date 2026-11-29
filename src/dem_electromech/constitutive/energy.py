from __future__ import annotations

import math

import torch

from dem_electromech.config import MaterialConfig
from dem_electromech.constitutive.kinematics import Kinematics


def neo_hookean_energy(kin: Kinematics, mu: float, kappa: float) -> torch.Tensor:
    return 0.5 * mu * (kin.I1_bar - 3.0) + 0.5 * kappa * (kin.J - 1.0) ** 2


def gent_energy(
    kin: Kinematics,
    mu: float,
    kappa: float,
    im: float,
    eps_clamp: float = 1e-6,
) -> torch.Tensor:
    ratio = (kin.I1_bar - 3.0) / im
    # Keep argument strictly positive; add strong quadratic penalty if exceeded
    excess = torch.relu(ratio - (1.0 - eps_clamp))
    safe_arg = torch.clamp(1.0 - ratio, min=eps_clamp)
    dev = -0.5 * mu * im * torch.log(safe_arg) + 1e3 * mu * (excess**2)
    vol = 0.5 * kappa * (kin.J - 1.0) ** 2
    return dev + vol


def mooney_rivlin_energy(
    kin: Kinematics,
    mu: float,
    kappa: float,
    c01: float = 0.0,
) -> torch.Tensor:
    c10 = 0.5 * mu
    return (
        c10 * (kin.I1_bar - 3.0)
        + c01 * (kin.I2_bar - 3.0)
        + 0.5 * kappa * (kin.J - 1.0) ** 2
    )


def anisotropic_rivlin_energy(
    kin: Kinematics,
    mu: float,
    kappa: float,
    zeta1: float,
    fiber_angle_deg: float,
) -> torch.Tensor:
    theta = math.radians(fiber_angle_deg)
    a0 = torch.tensor(
        [math.cos(theta), math.sin(theta), 0.0],
        device=kin.C.device,
        dtype=kin.C.dtype,
    )
    # I4 = a0^T C a0
    Ca0 = torch.einsum("nij,j->ni", kin.C, a0)
    I4 = torch.einsum("i,ni->n", a0, Ca0)

    log_J = torch.log(torch.clamp(kin.J, min=1e-6))
    return (
        0.5 * mu * ((kin.I1_bar - 3.0) + zeta1 * (I4 - 1.0) ** 2)
        + 0.5 * kappa * (log_J**2)
    )


def arruda_boyce_energy(
    kin: Kinematics,
    mu: float,
    kappa: float,
    n_chains: float = 5.0,
) -> torch.Tensor:
    I1 = kin.I1_bar
    N = n_chains
    dev = mu * (
        0.5 * (I1 - 3.0)
        + (1.0 / (20.0 * N)) * (I1**2 - 9.0)
        + (11.0 / (1050.0 * N**2)) * (I1**3 - 27.0)
        + (19.0 / (7000.0 * N**3)) * (I1**4 - 81.0)
        + (519.0 / (673750.0 * N**4)) * (I1**5 - 243.0)
    )
    return dev + 0.5 * kappa * (kin.J - 1.0) ** 2


def electrostatic_coupling_energy(kin: Kinematics, eps: float) -> torch.Tensor:
    if kin.E is None:
        return torch.zeros_like(kin.J)
    # Solve F^T y = E  =>  y = F^{-T} E
    y = torch.linalg.solve(kin.F.transpose(-1, -2), kin.E.unsqueeze(-1)).squeeze(-1)
    norm_sq = torch.sum(y * y, dim=-1)
    return -0.5 * eps * kin.J * norm_sq


def compute_energy_densities(
    kin: Kinematics,
    material: MaterialConfig,
    u: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if material.model == "neo_hookean":
        psi_mech = neo_hookean_energy(kin, material.mu, material.kappa)
    elif material.model == "gent":
        psi_mech = gent_energy(kin, material.mu, material.kappa, material.im)
    elif material.model == "mooney_rivlin":
        psi_mech = mooney_rivlin_energy(kin, material.mu, material.kappa, material.c01)
    elif material.model == "anisotropic_rivlin":
        psi_mech = anisotropic_rivlin_energy(
            kin, material.mu, material.kappa, material.zeta1, material.fiber_angle_deg
        )
    elif material.model == "arruda_boyce":
        psi_mech = arruda_boyce_energy(kin, material.mu, material.kappa, material.n_chains)
    else:
        raise ValueError(f"Unknown constitutive model: {material.model!r}")

    if material.body_force is not None and u is not None:
        bf = torch.tensor(material.body_force, device=u.device, dtype=u.dtype)
        psi_mech = psi_mech - torch.sum(u * bf, dim=-1)

    psi_elec = electrostatic_coupling_energy(kin, material.eps)
    return psi_mech, psi_elec
