import math

import torch

from dem_electromech.config import MaterialConfig
from dem_electromech.constitutive import (
    anisotropic_rivlin_energy,
    cauchy_stress,
    compute_kinematics,
    compute_kinematics_from_gradients,
    electrostatic_coupling_energy,
    first_piola_kirchhoff_stress,
    gent_energy,
    mooney_rivlin_energy,
    neo_hookean_energy,
    von_mises_stress,
)


def test_identity_deformation_zero_energy_and_stress():
    F = torch.eye(3, dtype=torch.float64).unsqueeze(0).repeat(5, 1, 1)
    E = torch.zeros((5, 3), dtype=torch.float64)
    kin = compute_kinematics_from_gradients(F, E)

    assert torch.allclose(kin.J, torch.ones(5, dtype=torch.float64))
    assert torch.allclose(kin.I1_bar, torch.full((5,), 3.0, dtype=torch.float64))
    assert torch.allclose(neo_hookean_energy(kin, mu=10.0, kappa=1e4), torch.zeros(5, dtype=torch.float64))
    assert torch.allclose(gent_energy(kin, mu=10.0, kappa=1e4, im=5.0), torch.zeros(5, dtype=torch.float64))
    assert torch.allclose(mooney_rivlin_energy(kin, mu=10.0, kappa=1e4, c01=2.0), torch.zeros(5, dtype=torch.float64))
    assert torch.allclose(
        anisotropic_rivlin_energy(kin, mu=10.0, kappa=1e4, zeta1=2.0, fiber_angle_deg=30.0),
        torch.zeros(5, dtype=torch.float64),
    )
    assert torch.allclose(electrostatic_coupling_energy(kin, eps=2.5), torch.zeros(5, dtype=torch.float64))

    mat = MaterialConfig(model="neo_hookean", mu=10.0, kappa=1e4, eps=2.5)
    P = first_piola_kirchhoff_stress(F, mat, E=E)
    sigma = cauchy_stress(P, F)
    vm = von_mises_stress(sigma)
    assert torch.allclose(P, torch.zeros_like(P), atol=1e-10)
    assert torch.allclose(vm, torch.zeros_like(vm), atol=1e-10)


def test_linear_field_kinematics_autograd():
    x = torch.rand((12, 3), dtype=torch.float64, requires_grad=True)
    # Affine deformation: u = A x, phi = -E0 . x
    A = torch.tensor([[0.2, 0.05, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, -0.3]], dtype=torch.float64)
    E0 = torch.tensor([0.0, 0.0, 2.5], dtype=torch.float64)
    u = x @ A.T
    phi = -(x @ E0).unsqueeze(-1)

    kin = compute_kinematics(x, u, phi=phi, create_graph=False)
    expected_F = (torch.eye(3, dtype=torch.float64) + A).unsqueeze(0).expand(12, 3, 3)
    assert torch.allclose(kin.F, expected_F, atol=1e-12)
    assert kin.E is not None
    assert torch.allclose(kin.E, E0.unsqueeze(0).expand(12, 3), atol=1e-12)


def test_electrostatic_energy_equibiaxial():
    # For F = diag(lam, lam, lam^-2), J=1, E = (0, 0, E3):
    # F^{-T} E = (0, 0, lam^2 E3) => psi_elec = -0.5 * eps * lam^4 * E3^2
    lam = 1.25
    eps = 3.5
    e3 = 2.0
    F = torch.diag(torch.tensor([lam, lam, lam ** (-2.0)], dtype=torch.float64)).unsqueeze(0)
    E = torch.tensor([[0.0, 0.0, e3]], dtype=torch.float64)
    kin = compute_kinematics_from_gradients(F, E)
    psi_e = electrostatic_coupling_energy(kin, eps=eps)
    expected = -0.5 * eps * (lam**4) * (e3**2)
    assert math.isclose(float(psi_e.item()), expected, rel_tol=1e-12)


def test_uniaxial_neohookean_stress_vs_finite_difference():
    F = torch.diag(torch.tensor([1.3, 1.0 / math.sqrt(1.3), 1.0 / math.sqrt(1.3)], dtype=torch.float64)).unsqueeze(0)
    mat = MaterialConfig(model="neo_hookean", mu=5.0, kappa=1e3, eps=0.0)
    P = first_piola_kirchhoff_stress(F, mat, E=None)

    # Central finite difference check on P_00
    h = 1e-6
    F_plus = F.clone()
    F_minus = F.clone()
    F_plus[0, 0, 0] += h
    F_minus[0, 0, 0] -= h
    e_plus = neo_hookean_energy(compute_kinematics_from_gradients(F_plus), mat.mu, mat.kappa)
    e_minus = neo_hookean_energy(compute_kinematics_from_gradients(F_minus), mat.mu, mat.kappa)
    fd_p00 = (e_plus - e_minus) / (2.0 * h)
    assert torch.allclose(P[0, 0, 0], fd_p00[0], rtol=1e-6)
