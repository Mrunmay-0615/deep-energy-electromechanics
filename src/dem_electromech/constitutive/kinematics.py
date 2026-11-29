from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.autograd import grad


@dataclass
class Kinematics:

    F: torch.Tensor  # (N, 3, 3) deformation gradient I + grad_X(u)
    J: torch.Tensor  # (N,) determinant det(F)
    C: torch.Tensor  # (N, 3, 3) right Cauchy-Green tensor F^T F
    I1: torch.Tensor  # (N,) trace(C)
    I1_bar: torch.Tensor  # (N,) J^(-2/3) * I1
    I2_bar: torch.Tensor  # (N,) J^(-4/3) * I2
    E: torch.Tensor | None  # (N, 3) nominal electric field -grad_X(phi)


def compute_kinematics_from_gradients(
    F: torch.Tensor,
    E: torch.Tensor | None = None,
    j_min: float = 1e-6,
) -> Kinematics:
    J = torch.linalg.det(F)
    J_safe = torch.clamp(J, min=j_min)
    C = torch.matmul(F.transpose(-1, -2), F)
    I1 = C[..., 0, 0] + C[..., 1, 1] + C[..., 2, 2]
    I1_bar = I1 * (J_safe ** (-2.0 / 3.0))

    # I2 = 0.5 * (tr(C)^2 - tr(C^2))
    C_sq_tr = torch.sum(C * C.transpose(-1, -2), dim=(-2, -1))
    I2 = 0.5 * (I1 * I1 - C_sq_tr)
    I2_bar = I2 * (J_safe ** (-4.0 / 3.0))

    return Kinematics(F=F, J=J, C=C, I1=I1, I1_bar=I1_bar, I2_bar=I2_bar, E=E)


def compute_kinematics(
    x: torch.Tensor,
    u: torch.Tensor,
    phi: torch.Tensor | None = None,
    create_graph: bool = True,
) -> Kinematics:
    ones = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
    grad_ux = grad(u[:, 0], x, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
    grad_uy = grad(u[:, 1], x, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
    grad_uz = grad(u[:, 2], x, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]

    eye = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0)
    F = eye + torch.stack([grad_ux, grad_uy, grad_uz], dim=1)  # (N, 3, 3)

    E: torch.Tensor | None = None
    if phi is not None:
        phi_1d = phi.squeeze(-1)
        grad_phi = grad(
            phi_1d, x, grad_outputs=ones, create_graph=create_graph, retain_graph=True
        )[0]
        E = -grad_phi

    return compute_kinematics_from_gradients(F, E)
