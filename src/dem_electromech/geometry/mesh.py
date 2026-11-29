from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from dem_electromech.config import GeometryConfig
from dem_electromech.geometry.quadrature import reference_quadrature_1d


@dataclass
class QuadratureMesh:

    points: torch.Tensor  # (N, 3) Cartesian reference coordinates
    weights: torch.Tensor  # (N,) integration weights dV
    geometry: GeometryConfig

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def total_volume(self) -> float:
        return float(self.weights.sum().item())

    def to(self, device: torch.device, dtype: torch.dtype) -> QuadratureMesh:
        return QuadratureMesh(
            points=self.points.to(device=device, dtype=dtype),
            weights=self.weights.to(device=device, dtype=dtype),
            geometry=self.geometry,
        )


def _axis_quadrature(
    vmin: float,
    vmax: float,
    n_elements: int,
    rule: str,
) -> tuple[np.ndarray, np.ndarray]:
    ref_xi, ref_w = reference_quadrature_1d(rule)
    edges = np.linspace(vmin, vmax, n_elements + 1)
    h_half = 0.5 * (edges[1:] - edges[:-1])  # (n_el,)
    centers = 0.5 * (edges[1:] + edges[:-1])  # (n_el,)

    pts = centers[:, None] + h_half[:, None] * ref_xi[None, :]
    wts = h_half[:, None] * ref_w[None, :]
    return pts.reshape(-1), wts.reshape(-1)


def build_cuboid_mesh(geom: GeometryConfig) -> QuadratureMesh:
    px, wx = _axis_quadrature(geom.xmin, geom.xmax, geom.nx, geom.quadrature)
    py, wy = _axis_quadrature(geom.ymin, geom.ymax, geom.ny, geom.quadrature)
    pz, wz = _axis_quadrature(geom.zmin, geom.zmax, geom.nz, geom.quadrature)

    X, Y, Z = np.meshgrid(px, py, pz, indexing="ij")
    WX, WY, WZ = np.meshgrid(wx, wy, wz, indexing="ij")

    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    wts = (WX * WY * WZ).ravel()

    return QuadratureMesh(
        points=torch.from_numpy(pts).to(torch.float64),
        weights=torch.from_numpy(wts).to(torch.float64),
        geometry=geom,
    )


def build_cylinder_mesh(geom: GeometryConfig) -> QuadratureMesh:
    pr, wr = _axis_quadrature(geom.rmin, geom.rmax, geom.nx, geom.quadrature)
    pt, wt = _axis_quadrature(0.0, 2.0 * np.pi, geom.ny, geom.quadrature)
    pz, wz = _axis_quadrature(geom.zmin, geom.zmax, geom.nz, geom.quadrature)

    R, T, Z = np.meshgrid(pr, pt, pz, indexing="ij")
    WR, WT, WZ = np.meshgrid(wr, wt, wz, indexing="ij")

    X = R * np.cos(T)
    Y = R * np.sin(T)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    wts = (R * WR * WT * WZ).ravel()

    return QuadratureMesh(
        points=torch.from_numpy(pts).to(torch.float64),
        weights=torch.from_numpy(wts).to(torch.float64),
        geometry=geom,
    )


def build_sphere_octant_mesh(geom: GeometryConfig) -> QuadratureMesh:
    pr, wr = _axis_quadrature(geom.rmin, geom.rmax, geom.nx, geom.quadrature)
    pt, wt = _axis_quadrature(0.0, 0.5 * np.pi, geom.ny, geom.quadrature)
    pp, wp = _axis_quadrature(0.0, 0.5 * np.pi, geom.nz, geom.quadrature)

    R, T, P = np.meshgrid(pr, pt, pp, indexing="ij")
    WR, WT, WP = np.meshgrid(wr, wt, wp, indexing="ij")

    sin_t = np.sin(T)
    X = R * sin_t * np.cos(P)
    Y = R * sin_t * np.sin(P)
    Z = R * np.cos(T)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    wts = ((R**2) * sin_t * WR * WT * WP).ravel()

    return QuadratureMesh(
        points=torch.from_numpy(pts).to(torch.float64),
        weights=torch.from_numpy(wts).to(torch.float64),
        geometry=geom,
    )


def _plate_hole_map(
    s: np.ndarray,
    alpha: np.ndarray,
    r_hole: float,
    half_len: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_out = np.where(
        alpha <= 0.25 * np.pi,
        half_len / np.cos(np.minimum(alpha, 0.49 * np.pi)),
        half_len / np.sin(np.maximum(alpha, 1e-12)),
    )
    r = r_hole + s * (r_out - r_hole)
    X = r * np.cos(alpha)
    Y = r * np.sin(alpha)
    det_j = r * (r_out - r_hole)
    return X, Y, det_j


def build_plate_with_hole_mesh(geom: GeometryConfig) -> QuadratureMesh:
    half_len = geom.xmax
    r_hole = geom.rmin
    ps, ws = _axis_quadrature(0.0, 1.0, geom.nx, geom.quadrature)
    n_half = max(1, geom.ny // 2)
    pa1, wa1 = _axis_quadrature(0.0, 0.25 * np.pi, n_half, geom.quadrature)
    pa2, wa2 = _axis_quadrature(0.25 * np.pi, 0.5 * np.pi, n_half, geom.quadrature)
    pa = np.concatenate([pa1, pa2])
    wa = np.concatenate([wa1, wa2])
    pz, wz = _axis_quadrature(geom.zmin, geom.zmax, geom.nz, geom.quadrature)

    S, A, Z = np.meshgrid(ps, pa, pz, indexing="ij")
    WS, WA, WZ = np.meshgrid(ws, wa, wz, indexing="ij")
    X, Y, det_j = _plate_hole_map(S, A, r_hole, half_len)

    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    wts = (det_j * WS * WA * WZ).ravel()

    return QuadratureMesh(
        points=torch.from_numpy(pts).to(torch.float64),
        weights=torch.from_numpy(wts).to(torch.float64),
        geometry=geom,
    )


def build_semi_cylinder_mesh(geom: GeometryConfig) -> QuadratureMesh:
    pr, wr = _axis_quadrature(geom.rmin, geom.rmax, geom.nx, geom.quadrature)
    pt, wt = _axis_quadrature(0.0, 0.5 * np.pi, geom.ny, geom.quadrature)
    pz, wz = _axis_quadrature(geom.zmin, geom.zmax, geom.nz, geom.quadrature)

    R, T, Z = np.meshgrid(pr, pt, pz, indexing="ij")
    WR, WT, WZ = np.meshgrid(wr, wt, wz, indexing="ij")

    X = R * np.cos(T)
    Y = R * np.sin(T)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    wts = (R * WR * WT * WZ).ravel()

    return QuadratureMesh(
        points=torch.from_numpy(pts).to(torch.float64),
        weights=torch.from_numpy(wts).to(torch.float64),
        geometry=geom,
    )


def build_mesh(geom: GeometryConfig) -> QuadratureMesh:
    if geom.kind == "cuboid":
        return build_cuboid_mesh(geom)
    if geom.kind == "cylinder":
        return build_cylinder_mesh(geom)
    if geom.kind == "sphere":
        return build_sphere_octant_mesh(geom)
    if geom.kind == "plate_with_hole":
        return build_plate_with_hole_mesh(geom)
    if geom.kind == "semi_cylinder":
        return build_semi_cylinder_mesh(geom)
    raise ValueError(f"Unknown geometry kind: {geom.kind!r}")


def build_eval_grid(
    geom: GeometryConfig,
    nx: int = 20,
    ny: int = 20,
    nz: int = 10,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    if geom.kind == "cuboid":
        xs = np.linspace(geom.xmin, geom.xmax, nx)
        ys = np.linspace(geom.ymin, geom.ymax, ny)
        zs = np.linspace(geom.zmin, geom.zmax, nz)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        return pts, (nx, ny, nz)
    if geom.kind == "cylinder":
        rs = np.linspace(geom.rmin, geom.rmax, nx)
        ts = np.linspace(0.0, 2.0 * np.pi, ny, endpoint=False)
        zs = np.linspace(geom.zmin, geom.zmax, nz)
        R, T, Z = np.meshgrid(rs, ts, zs, indexing="ij")
        X = R * np.cos(T)
        Y = R * np.sin(T)
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        return pts, (nx, ny, nz)
    if geom.kind == "sphere":
        rs = np.linspace(geom.rmin, geom.rmax, nx)
        ts = np.linspace(0.0, 0.5 * np.pi, ny)
        ps = np.linspace(0.0, 0.5 * np.pi, nz)
        R, T, P = np.meshgrid(rs, ts, ps, indexing="ij")
        X = R * np.sin(T) * np.cos(P)
        Y = R * np.sin(T) * np.sin(P)
        Z = R * np.cos(T)
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        return pts, (nx, ny, nz)
    if geom.kind == "plate_with_hole":
        ss = np.linspace(0.0, 1.0, nx)
        aa = np.linspace(0.0, 0.5 * np.pi, ny)
        zs = np.linspace(geom.zmin, geom.zmax, nz)
        S, A, Z = np.meshgrid(ss, aa, zs, indexing="ij")
        X, Y, _ = _plate_hole_map(S, A, geom.rmin, geom.xmax)
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        return pts, (nx, ny, nz)
    if geom.kind == "semi_cylinder":
        rs = np.linspace(geom.rmin, geom.rmax, nx)
        ts = np.linspace(0.0, 0.5 * np.pi, ny)
        zs = np.linspace(geom.zmin, geom.zmax, nz)
        R, T, Z = np.meshgrid(rs, ts, zs, indexing="ij")
        X = R * np.cos(T)
        Y = R * np.sin(T)
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        return pts, (nx, ny, nz)
    raise ValueError(f"Unknown geometry kind: {geom.kind!r}")
