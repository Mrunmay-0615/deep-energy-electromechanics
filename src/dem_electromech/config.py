from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import yaml


@dataclass
class GeometryConfig:

    kind: Literal["cuboid", "cylinder", "sphere", "plate_with_hole", "semi_cylinder"] = "cuboid"
    # Cuboid bounds
    xmin: float = 0.0
    xmax: float = 1.0
    ymin: float = 0.0
    ymax: float = 1.0
    zmin: float = 0.0
    zmax: float = 1.0
    # Cylinder / sphere / hole bounds
    rmin: float = 0.0
    rmax: float = 1.0
    # Number of elements along each axis
    nx: int = 8
    ny: int = 8
    nz: int = 8
    # Quadrature rule
    quadrature: Literal["gauss2", "gauss3", "trapezoidal", "simpson"] = "gauss2"

    @property
    def lx(self) -> float:
        return self.xmax - self.xmin

    @property
    def ly(self) -> float:
        return self.ymax - self.ymin

    @property
    def lz(self) -> float:
        return self.zmax - self.zmin


@dataclass
class MaterialConfig:

    model: Literal[
        "neo_hookean", "gent", "mooney_rivlin", "anisotropic_rivlin", "arruda_boyce"
    ] = "neo_hookean"
    mu: float = 1.0
    kappa: float = 1e4
    eps: float = 1.0
    # Gent model locking parameter
    im: float = 4.0
    # Arruda-Boyce chain segments parameter
    n_chains: float = 5.0
    # Mooney-Rivlin second shear modulus (c10 = mu/2, c01 = c01)
    c01: float = 0.0
    # Anisotropic Rivlin fiber parameters (Sharma & Joglekar 2019)
    zeta1: float = 2.0
    fiber_angle_deg: float = 0.0
    # Applied voltage and external body force
    voltage: float = 0.0
    body_force: tuple[float, float, float] | None = None


@dataclass
class NetworkConfig:

    architecture: Literal["dual", "shared"] = "dual"
    u_hidden_dims: list[int] = field(default_factory=lambda: [32, 32, 32])
    phi_hidden_dims: list[int] = field(default_factory=lambda: [32, 32])
    activation: Literal["tanh", "silu", "gelu", "sin"] = "tanh"
    use_fourier_features: bool = False
    fourier_scale: float = 1.0
    fourier_dim: int = 16
    init_std: float = 0.1
    # For parametric DEM (conditioning on scalar parameter such as voltage)
    param_dim: int = 0
    # Enforce exact reflection symmetry about y=0 (ux, uz, phi even; uy odd)
    enforce_y_symmetry: bool = False


@dataclass
class SolverConfig:

    method: Literal["sgda_adam", "alternating_adam", "lbfgs_flip", "hybrid_adam_lbfgs", "bfgs"] = (
        "alternating_adam"
    )
    # BFGS only: if > 0, first solve with kappa = kappa_warmup * mu, then the target kappa
    kappa_warmup: float = 0.0
    epochs: int = 500
    lr_u: float = 1e-2
    lr_phi: float = 1e-2
    phi_steps_per_u: int = 1
    scheduler: Literal["none", "cosine", "linear", "exponential"] = "cosine"
    min_lr_factor: float = 0.05
    grad_clip: float | None = 10.0
    # Hybrid Adam warmup -> L-BFGS polish
    lbfgs_steps: int = 50
    lbfgs_lr: float = 1.0
    # Precision & device
    dtype: Literal["float32", "float64"] = "float32"
    device: str = "auto"
    seed: int = 42
    log_every: int = 50


@dataclass
class ExperimentConfig:

    problem: str = "uniform_cube"
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    material: MaterialConfig = field(default_factory=MaterialConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        geom = GeometryConfig(**data.get("geometry", {}))
        mat_data = dict(data.get("material", {}))
        if mat_data.get("body_force") is not None:
            mat_data["body_force"] = tuple(float(v) for v in mat_data["body_force"])
        for k in ("mu", "kappa", "eps", "im", "n_chains", "c01", "zeta1", "fiber_angle_deg", "voltage"):
            if k in mat_data and mat_data[k] is not None:
                mat_data[k] = float(mat_data[k])
        mat = MaterialConfig(**mat_data)
        net = NetworkConfig(**data.get("network", {}))
        sol = SolverConfig(**data.get("solver", {}))
        return cls(
            problem=data.get("problem", "uniform_cube"),
            geometry=geom,
            material=mat,
            network=net,
            solver=sol,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)


def resolve_device(device_str: str, dtype: torch.dtype) -> torch.device:
    if device_str != "auto":
        dev = torch.device(device_str)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    # Apple MPS does not support float64
    if dev.type == "mps" and dtype == torch.float64:
        return torch.device("cpu")
    return dev


def resolve_dtype(dtype_str: str) -> torch.dtype:
    return torch.float64 if dtype_str == "float64" else torch.float32
