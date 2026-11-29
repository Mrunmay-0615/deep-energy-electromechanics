from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from dem_electromech.config import GeometryConfig


class TrialFunction(ABC):

    @abstractmethod
    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map raw network outputs to BC-satisfying (u [N,3], phi [N,1])."""


class SymmetryPlanesTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig, symmetric_voltage: bool = False) -> None:
        self.geom = geom
        self.symmetric_voltage = symmetric_voltage

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        sx = (x[:, 0] - g.xmin) / g.lx
        sy = (x[:, 1] - g.ymin) / g.ly
        sz = (x[:, 2] - g.zmin) / g.lz

        ux = sx * u_raw[:, 0]
        uy = sy * u_raw[:, 1]
        uz = sz * u_raw[:, 2]
        u = torch.stack([ux, uy, uz], dim=-1)

        # Normalized distance factor vanishes at z = zmin (sz=0) and z = zmax (sz=1)
        b_phi = sz * (1.0 - sz)
        offset = -0.5 * voltage if self.symmetric_voltage else 0.0
        a_phi = sz * voltage + offset
        phi = (a_phi + b_phi * phi_raw.squeeze(-1)).unsqueeze(-1)
        return u, phi


class BilayerCantileverTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig) -> None:
        self.geom = geom

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        # Multiply by (x - xmin) directly so O(1) network outputs produce O(L) bending deflections
        u = (x[:, 0] - g.xmin).unsqueeze(-1) * u_raw

        z = x[:, 2]
        # Active layer z > 0: zn in (0, 1]; passive layer z <= 0: zn = 0 => phi = 0, E = 0
        zn = torch.relu(z) / g.zmax
        phi = (zn * (1.0 - zn) * phi_raw.squeeze(-1) + zn * voltage).unsqueeze(-1)
        return u, phi


class SegmentedBeamTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig, n_segments: int = 5) -> None:
        self.geom = geom
        self.n_segments = n_segments

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        sx = (x[:, 0] - g.xmin) / g.lx
        u = (x[:, 0] - g.xmin).unsqueeze(-1) * u_raw

        z = x[:, 2]
        seg_idx = torch.clamp(
            torch.floor(sx * self.n_segments).long(), min=0, max=self.n_segments - 1
        )
        # Even segments (0, 2, 4): active top layer z > 0
        # Odd segments (1, 3): active bottom layer z < 0
        is_top = (seg_idx % 2 == 0).to(x.dtype)
        zn_top = torch.relu(z) / g.zmax
        zn_bot = torch.relu(-z) / abs(g.zmin)

        phi_top = zn_top * (1.0 - zn_top) * phi_raw.squeeze(-1) + zn_top * voltage
        phi_bot = zn_bot * (1.0 - zn_bot) * phi_raw.squeeze(-1) + zn_bot * voltage
        phi = (is_top * phi_top + (1.0 - is_top) * phi_bot).unsqueeze(-1)
        return u, phi


class CircularMembraneTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig) -> None:
        self.geom = geom

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        r2_norm = (x[:, 0] ** 2 + x[:, 1] ** 2) / (g.rmax**2)
        rim_factor = (1.0 - r2_norm).unsqueeze(-1)
        u = rim_factor * u_raw

        sz = (x[:, 2] - g.zmin) / g.lz
        phi = (sz * (1.0 - sz) * phi_raw.squeeze(-1) + sz * voltage).unsqueeze(-1)
        return u, phi


class MechanicalCantileverTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig) -> None:
        self.geom = geom

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sx = (x[:, 0] - self.geom.xmin) / self.geom.lx
        u = sx.unsqueeze(-1) * u_raw
        phi = torch.zeros_like(phi_raw)
        return u, phi


class CylindricalTubeTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig) -> None:
        self.geom = geom

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        r = torch.sqrt(torch.clamp(x[:, 0] ** 2 + x[:, 1] ** 2, min=1e-12))
        sz = (x[:, 2] - g.zmin) / g.lz

        # Radial displacement projected along e_r = (x/r, y/r) + axial displacement u_z(zmin)=0
        u_r = u_raw[:, 0]
        ux = (x[:, 0] / r) * u_r
        uy = (x[:, 1] / r) * u_r
        uz = sz * u_raw[:, 2]
        u = torch.stack([ux, uy, uz], dim=-1)

        s_r = (r - g.rmin) / max(g.rmax - g.rmin, 1e-12)
        a_phi = voltage * torch.log(r / g.rmin) / torch.log(
            torch.tensor(g.rmax / g.rmin, device=x.device, dtype=x.dtype)
        )
        phi = (a_phi + s_r * (1.0 - s_r) * phi_raw.squeeze(-1)).unsqueeze(-1)
        return u, phi


class SphericalShellTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig) -> None:
        self.geom = geom

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        r = torch.sqrt(torch.clamp(x[:, 0] ** 2 + x[:, 1] ** 2 + x[:, 2] ** 2, min=1e-12))

        ux = (x[:, 0] / g.rmax) * u_raw[:, 0]
        uy = (x[:, 1] / g.rmax) * u_raw[:, 1]
        uz = (x[:, 2] / g.rmax) * u_raw[:, 2]
        u = torch.stack([ux, uy, uz], dim=-1)

        s_r = (r - g.rmin) / max(g.rmax - g.rmin, 1e-12)
        inv_span = (1.0 / g.rmin) - (1.0 / g.rmax)
        a_phi = voltage * ((1.0 / g.rmin) - (1.0 / r)) / inv_span
        phi = (a_phi + s_r * (1.0 - s_r) * phi_raw.squeeze(-1)).unsqueeze(-1)
        return u, phi


class PlateWithHoleTrial(TrialFunction):

    def __init__(self, geom: GeometryConfig, end_disp_x: float = 0.5) -> None:
        self.geom = geom
        self.end_disp_x = end_disp_x

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        sx = (x[:, 0] - g.xmin) / g.lx
        sy = (x[:, 1] - g.ymin) / g.ly
        sz = (x[:, 2] - g.zmin) / g.lz

        # Vanishes at x=0 and x=xmax, equals end_disp_x at x=xmax
        ux = sx * self.end_disp_x + sx * (1.0 - sx) * u_raw[:, 0]
        uy = sy * u_raw[:, 1]
        uz = sz * u_raw[:, 2]
        u = torch.stack([ux, uy, uz], dim=-1)

        phi = (sz * (1.0 - sz) * phi_raw.squeeze(-1) + sz * voltage).unsqueeze(-1)
        return u, phi


class SemiCylindricalShellTrial(TrialFunction):
    """Quarter semi-cylindrical shell (Lee et al. 2024 Sec. 3.3.2 / Kadapa 2020).

    BCs: clamped at Y=0 (u=v=w=0), X=0 symmetry (u=0), Z=0 symmetry (w=0),
    phi(R=rmin)=0, phi(R=rmax)=V.
    """

    def __init__(self, geom: GeometryConfig) -> None:
        self.geom = geom

    def apply(
        self,
        x: torch.Tensor,
        u_raw: torch.Tensor,
        phi_raw: torch.Tensor,
        voltage: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.geom
        r = torch.sqrt(torch.clamp(x[:, 0] ** 2 + x[:, 1] ** 2, min=1e-12))
        sx = x[:, 0] / g.rmax
        sy = x[:, 1] / g.rmax
        sz = (x[:, 2] - g.zmin) / max(g.lz, 1e-12)

        ux = sx * sy * u_raw[:, 0]
        uy = sy * u_raw[:, 1]
        uz = sy * sz * u_raw[:, 2]
        u = torch.stack([ux, uy, uz], dim=-1)

        s_r = (r - g.rmin) / max(g.rmax - g.rmin, 1e-12)
        a_phi = voltage * s_r
        phi = (a_phi + s_r * (1.0 - s_r) * phi_raw.squeeze(-1)).unsqueeze(-1)
        return u, phi
