from __future__ import annotations

import torch
from torch.autograd import grad

from dem_electromech.config import MaterialConfig
from dem_electromech.constitutive.energy import compute_energy_densities
from dem_electromech.constitutive.kinematics import compute_kinematics_from_gradients


def first_piola_kirchhoff_stress(
    F: torch.Tensor,
    material: MaterialConfig,
    E: torch.Tensor | None = None,
    include_maxwell: bool = True,
) -> torch.Tensor:
    F_req = F.detach().clone().requires_grad_(True)
    E_in = E.detach() if (E is not None and include_maxwell) else None
    kin = compute_kinematics_from_gradients(F_req, E_in)
    psi_mech, psi_elec = compute_energy_densities(kin, material)
    psi_total = psi_mech + psi_elec
    P = grad(psi_total.sum(), F_req, create_graph=False)[0]
    return P


def cauchy_stress(P: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    J = torch.linalg.det(F).unsqueeze(-1).unsqueeze(-1)
    return torch.matmul(P, F.transpose(-1, -2)) / J


def von_mises_stress(sigma: torch.Tensor) -> torch.Tensor:
    tr = (sigma[..., 0, 0] + sigma[..., 1, 1] + sigma[..., 2, 2]) / 3.0
    eye = torch.eye(3, device=sigma.device, dtype=sigma.dtype).unsqueeze(0)
    dev = sigma - tr.unsqueeze(-1).unsqueeze(-1) * eye
    s_norm_sq = torch.sum(dev * dev, dim=(-2, -1))
    return torch.sqrt(torch.clamp(1.5 * s_norm_sq, min=0.0))
