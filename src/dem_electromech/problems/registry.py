from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dem_electromech.config import (
    ExperimentConfig,
    GeometryConfig,
    MaterialConfig,
    NetworkConfig,
    SolverConfig,
)
from dem_electromech.constitutive.kinematics import compute_kinematics
from dem_electromech.constitutive.stress import (
    cauchy_stress,
    first_piola_kirchhoff_stress,
    von_mises_stress,
)
from dem_electromech.geometry.mesh import build_eval_grid
from dem_electromech.models.networks import CoupledDEMNet
from dem_electromech.models.trial_functions import (
    BilayerCantileverTrial,
    CircularMembraneTrial,
    CylindricalTubeTrial,
    MechanicalCantileverTrial,
    PlateWithHoleTrial,
    SegmentedBeamTrial,
    SemiCylindricalShellTrial,
    SphericalShellTrial,
    SymmetryPlanesTrial,
    TrialFunction,
)


@dataclass
class EvaluationOutput:

    coords: np.ndarray  # (N, 3) reference coordinates
    deformed: np.ndarray  # (N, 3) deformed coordinates X + u
    u: np.ndarray  # (N, 3) displacements
    phi: np.ndarray  # (N,) electric potential
    electric_field: np.ndarray  # (N, 3) nominal electric field
    jacobian: np.ndarray  # (N,) det(F)
    von_mises: np.ndarray  # (N,) Von Mises equivalent Cauchy stress
    grid_shape: tuple[int, int, int]


def list_problems() -> list[str]:
    return [
        "uniform_cube",
        "pull_in_instability",
        "bilayer_bending",
        "anisotropic_beam",
        "circular_membrane",
        "mechanical_cantilever",
        "hollow_tube",
        "spherical_shell",
        "plate_with_hole",
        "anisotropic_bilayer",
        "semi_cylindrical_shell",
    ]


def build_trial_function(cfg: ExperimentConfig) -> TrialFunction:
    p = cfg.problem
    if p == "uniform_cube":
        return SymmetryPlanesTrial(cfg.geometry, symmetric_voltage=False)
    if p == "pull_in_instability":
        return SymmetryPlanesTrial(cfg.geometry, symmetric_voltage=True)
    if p in ("bilayer_bending", "anisotropic_bilayer"):
        return BilayerCantileverTrial(cfg.geometry)
    if p == "anisotropic_beam":
        return SegmentedBeamTrial(cfg.geometry, n_segments=5)
    if p == "circular_membrane":
        return CircularMembraneTrial(cfg.geometry)
    if p == "mechanical_cantilever":
        return MechanicalCantileverTrial(cfg.geometry)
    if p == "hollow_tube":
        return CylindricalTubeTrial(cfg.geometry)
    if p == "spherical_shell":
        return SphericalShellTrial(cfg.geometry)
    if p == "plate_with_hole":
        return PlateWithHoleTrial(cfg.geometry, end_disp_x=0.5)
    if p == "semi_cylindrical_shell":
        return SemiCylindricalShellTrial(cfg.geometry)
    raise ValueError(f"Unknown problem: {p!r}. Choose from {list_problems()}")


def default_config(problem: str) -> ExperimentConfig:
    if problem == "uniform_cube":
        # Section 4.1 of thesis (Kadapa & Hossain 2020 / Henann et al. 2013)
        return ExperimentConfig(
            problem="uniform_cube",
            geometry=GeometryConfig(
                kind="cuboid",
                xmin=0.0,
                xmax=1.0,
                ymin=0.0,
                ymax=1.0,
                zmin=0.0,
                zmax=1.0,
                nx=5,
                ny=5,
                nz=5,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="gent",
                mu=1.0,
                kappa=1e4,
                eps=1.0,
                im=4.0,
                voltage=0.6,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[32, 32, 32],
                phi_hidden_dims=[24, 24],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=400,
                lr_u=5e-3,
                lr_phi=5e-3,
                phi_steps_per_u=1,
                lbfgs_steps=60,
                dtype="float64",
            ),
        )

    if problem == "pull_in_instability":
        # Section 4.2 of thesis (Joglekar 2014, ASME J. Appl. Mech.)
        return ExperimentConfig(
            problem="pull_in_instability",
            geometry=GeometryConfig(
                kind="cuboid",
                xmin=-2.5,
                xmax=2.5,
                ymin=-2.5,
                ymax=2.5,
                zmin=-0.5,
                zmax=0.5,
                nx=5,
                ny=5,
                nz=5,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="neo_hookean",
                mu=6.71e4,
                kappa=1e9,
                eps=61.98,  # consistent mm-kV units from JamPaper/Exp.ipynb
                voltage=18.0,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[32, 32, 32],
                phi_hidden_dims=[24, 24],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=400,
                lr_u=5e-3,
                lr_phi=5e-3,
                phi_steps_per_u=1,
                lbfgs_steps=60,
                dtype="float64",
            ),
        )

    if problem == "bilayer_bending":
        # Section 4.3 of thesis (3D bilayer DE bending actuator)
        return ExperimentConfig(
            problem="bilayer_bending",
            geometry=GeometryConfig(
                kind="cuboid",
                xmin=0.0,
                xmax=20.0,
                ymin=-2.0,
                ymax=2.0,
                zmin=-0.5,
                zmax=0.5,
                nx=16,
                ny=4,
                nz=4,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="neo_hookean",
                mu=1e4,
                kappa=1e7,
                eps=8.854 * 5.0,
                voltage=3.2,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[32, 32, 32],
                phi_hidden_dims=[32, 32],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=600,
                lr_u=5e-3,
                lr_phi=1e-2,
                phi_steps_per_u=2,
                lbfgs_steps=80,
                dtype="float64",
            ),
        )

    if problem == "anisotropic_beam":
        # Fiber-reinforced anisotropic DE beam with 5 alternating electrodes (Sharma & Joglekar 2019)
        return ExperimentConfig(
            problem="anisotropic_beam",
            geometry=GeometryConfig(
                kind="cuboid",
                xmin=0.0,
                xmax=40.0,
                ymin=-2.5,
                ymax=2.5,
                zmin=-0.5,
                zmax=0.5,
                nx=20,
                ny=4,
                nz=4,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="anisotropic_rivlin",
                mu=3e4,
                kappa=3e7,
                eps=8.854 * 5.0,
                zeta1=2.0,
                fiber_angle_deg=30.0,
                voltage=6.0,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[40, 40, 40],
                phi_hidden_dims=[32, 32],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=600,
                lr_u=5e-3,
                lr_phi=1e-2,
                phi_steps_per_u=2,
                lbfgs_steps=80,
                dtype="float64",
            ),
        )

    if problem == "circular_membrane":
        # Clamped circular Gent DE membrane under electric field + gravity body force
        return ExperimentConfig(
            problem="circular_membrane",
            geometry=GeometryConfig(
                kind="cylinder",
                rmin=0.0,
                rmax=10.0,
                zmin=0.0,
                zmax=1.0,
                nx=8,
                ny=12,
                nz=3,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="gent",
                mu=1e4,
                kappa=1e7,
                eps=8.854 * 5.0,
                im=50.0,
                voltage=4.0,
                body_force=(0.0, 0.0, -50.0),
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[32, 32, 32],
                phi_hidden_dims=[24, 24],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=500,
                lr_u=5e-3,
                lr_phi=5e-3,
                phi_steps_per_u=1,
                lbfgs_steps=60,
                dtype="float64",
            ),
        )

    if problem == "mechanical_cantilever":
        # Purely mechanical Neo-Hookean 3D cantilever beam under body force (baseline DEM)
        return ExperimentConfig(
            problem="mechanical_cantilever",
            geometry=GeometryConfig(
                kind="cuboid",
                xmin=0.0,
                xmax=4.0,
                ymin=0.0,
                ymax=1.0,
                zmin=0.0,
                zmax=1.0,
                nx=10,
                ny=4,
                nz=4,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="neo_hookean",
                mu=1e3,
                kappa=5e3,
                eps=0.0,
                voltage=0.0,
                body_force=(0.0, 0.0, -10.0),
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[32, 32, 32],
                phi_hidden_dims=[16],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=400,
                lr_u=5e-3,
                lbfgs_steps=80,
                dtype="float64",
            ),
        )

    if problem == "hollow_tube":
        # Hollow annular DE tube actuator (radial electric field between rmin and rmax)
        return ExperimentConfig(
            problem="hollow_tube",
            geometry=GeometryConfig(
                kind="cylinder",
                rmin=1.0,
                rmax=1.1,
                zmin=0.0,
                zmax=3.0,
                nx=3,
                ny=8,
                nz=4,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="neo_hookean",
                mu=1.0,
                kappa=1e4,
                eps=1.0,
                voltage=0.055,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[24, 24, 24],
                phi_hidden_dims=[20, 20],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=50,
                lr_u=5e-3,
                lr_phi=5e-3,
                lbfgs_steps=2000,
                lbfgs_lr=1.0,
                dtype="float64",
            ),
        )

    if problem == "spherical_shell":
        # Spherical DE balloon / shell (positive octant, radial electric field)
        return ExperimentConfig(
            problem="spherical_shell",
            geometry=GeometryConfig(
                kind="sphere",
                rmin=1.0,
                rmax=1.1,
                nx=3,
                ny=5,
                nz=5,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="neo_hookean",
                mu=1.0,
                kappa=1e4,
                eps=1.0,
                voltage=0.055,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[24, 24, 24],
                phi_hidden_dims=[20, 20],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=50,
                lr_u=5e-3,
                lr_phi=5e-3,
                lbfgs_steps=2000,
                lbfgs_lr=1.0,
                dtype="float64",
            ),
        )

    if problem == "plate_with_hole":
        # Perforated DE plate with central circular hole (Von Mises stress concentration)
        return ExperimentConfig(
            problem="plate_with_hole",
            geometry=GeometryConfig(
                kind="plate_with_hole",
                xmin=0.0,
                xmax=5.0,
                ymin=0.0,
                ymax=5.0,
                zmin=0.0,
                zmax=0.5,
                rmin=1.5,
                rmax=5.0,
                nx=6,
                ny=10,
                nz=2,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="neo_hookean",
                mu=1e4,
                kappa=1e6,
                eps=44.27,
                voltage=1.5,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[32, 32, 32],
                phi_hidden_dims=[24, 24],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=50,
                lr_u=3e-3,
                lr_phi=3e-3,
                lbfgs_steps=4000,
                lbfgs_lr=1.0,
                dtype="float64",
            ),
        )

    if problem == "anisotropic_bilayer":
        # Anisotropic fiber-reinforced bilayer strip (morphs from bending to helical twisting)
        return ExperimentConfig(
            problem="anisotropic_bilayer",
            geometry=GeometryConfig(
                kind="cuboid",
                xmin=0.0,
                xmax=20.0,
                ymin=-2.0,
                ymax=2.0,
                zmin=-0.5,
                zmax=0.5,
                nx=12,
                ny=2,
                nz=2,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="anisotropic_rivlin",
                mu=1e4,
                kappa=1e7,
                eps=44.27,
                zeta1=3.0,
                fiber_angle_deg=45.0,
                voltage=3.2,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[24, 24, 24],
                phi_hidden_dims=[24, 24],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="hybrid_adam_lbfgs",
                epochs=50,
                lr_u=3e-3,
                lr_phi=3e-3,
                lbfgs_steps=5000,
                lbfgs_lr=1.0,
                dtype="float64",
            ),
        )

    if problem == "semi_cylindrical_shell":
        # Semi-cylindrical DE shell buckling (Lee et al. 2024 Sec. 3.3.2 / Kadapa & Hossain 2020)
        return ExperimentConfig(
            problem="semi_cylindrical_shell",
            geometry=GeometryConfig(
                kind="semi_cylinder",
                rmin=19.75,
                rmax=20.25,
                zmin=0.0,
                zmax=100.0,
                nx=2,
                ny=8,
                nz=12,
                quadrature="gauss2",
            ),
            material=MaterialConfig(
                model="arruda_boyce",
                mu=1e4,
                kappa=1e7,
                eps=8.854 * 5.0,
                n_chains=5.0,
                voltage=3.0,
            ),
            network=NetworkConfig(
                architecture="dual",
                u_hidden_dims=[20, 20],
                phi_hidden_dims=[16, 16],
                activation="tanh",
            ),
            solver=SolverConfig(
                method="bfgs",
                kappa_warmup=100.0,
                epochs=0,
                lbfgs_steps=3000,
                dtype="float64",
            ),
        )

    raise ValueError(f"Unknown problem: {problem!r}. Choose from {list_problems()}")


def evaluate_solution(
    model: CoupledDEMNet,
    trial: TrialFunction,
    cfg: ExperimentConfig,
    nx: int = 16,
    ny: int = 16,
    nz: int = 8,
    params: torch.Tensor | None = None,
    voltage: float | None = None,
    compute_stress: bool = True,
) -> EvaluationOutput:
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    pts_np, grid_shape = build_eval_grid(cfg.geometry, nx=nx, ny=ny, nz=nz)
    x = torch.from_numpy(pts_np).to(device=device, dtype=dtype).requires_grad_(compute_stress)
    if params is not None:
        params = params.to(device=device, dtype=dtype)

    if compute_stress:
        u_raw, phi_raw = model(x, params=params)
        v_val = cfg.material.voltage if voltage is None else voltage
        u, phi = trial.apply(x, u_raw, phi_raw, voltage=v_val)
        kin = compute_kinematics(x, u, phi=phi if cfg.material.eps > 0 else None, create_graph=False)
        P = first_piola_kirchhoff_stress(kin.F, cfg.material, E=kin.E, include_maxwell=True)
        sigma = cauchy_stress(P, kin.F)
        vm = von_mises_stress(sigma)
        E_np = kin.E.detach().cpu().numpy() if kin.E is not None else np.zeros((len(pts_np), 3))
        J_np = kin.J.detach().cpu().numpy()
        vm_np = vm.detach().cpu().numpy()
    else:
        with torch.no_grad():
            u_raw, phi_raw = model(x, params=params)
            v_val = cfg.material.voltage if voltage is None else voltage
            u, phi = trial.apply(x, u_raw, phi_raw, voltage=v_val)
        E_np = np.zeros((len(pts_np), 3))
        J_np = np.ones((len(pts_np),))
        vm_np = np.zeros((len(pts_np),))

    u_np = u.detach().cpu().numpy()
    phi_np = phi.squeeze(-1).detach().cpu().numpy()

    return EvaluationOutput(
        coords=pts_np,
        deformed=pts_np + u_np,
        u=u_np,
        phi=phi_np,
        electric_field=E_np,
        jacobian=J_np,
        von_mises=vm_np,
        grid_shape=grid_shape,
    )
