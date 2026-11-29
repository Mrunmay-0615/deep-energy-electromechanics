from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from torch.func import grad, hessian, vmap

from dem_electromech.config import ExperimentConfig


@dataclass
class FEMReferenceResult:

    node_coords: np.ndarray  # (N_nodes, 3)
    node_u: np.ndarray  # (N_nodes, 3)
    normalized_energy: float
    grad_norm: float
    wall_time_sec: float


def _q2_1d(xi: float) -> tuple[np.ndarray, np.ndarray]:
    n = np.array([0.5 * xi * (xi - 1.0), 1.0 - xi * xi, 0.5 * xi * (xi + 1.0)], dtype=np.float64)
    dn = np.array([xi - 0.5, -2.0 * xi, xi + 0.5], dtype=np.float64)
    return n, dn


def _build_hex27_basis(n_gp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gp, gw = np.polynomial.legendre.leggauss(n_gp)
    N_list, dxi_list, deta_list, dzeta_list, w_list = [], [], [], [], []
    for a in range(n_gp):
        na, dna = _q2_1d(gp[a])
        for b in range(n_gp):
            nb, dnb = _q2_1d(gp[b])
            for c in range(n_gp):
                nc, dnc = _q2_1d(gp[c])
                N_loc = np.einsum("i,j,k->ijk", na, nb, nc).ravel()
                dxi_loc = np.einsum("i,j,k->ijk", dna, nb, nc).ravel()
                deta_loc = np.einsum("i,j,k->ijk", na, dnb, nc).ravel()
                dzeta_loc = np.einsum("i,j,k->ijk", na, nb, dnc).ravel()
                N_list.append(N_loc)
                dxi_list.append(dxi_loc)
                deta_list.append(deta_loc)
                dzeta_list.append(dzeta_loc)
                w_list.append(gw[a] * gw[b] * gw[c])
    dN_nat = np.stack([np.array(dxi_list), np.array(deta_list), np.array(dzeta_list)], axis=1)
    return np.array(N_list), dN_nat, np.array(w_list), np.array(gp)


def _det_inv_transpose_3x3(F: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form 3x3 determinant and F^{-T} via cofactors (smooth at F=I, no SVD)."""
    f00, f01, f02 = F[..., 0, 0], F[..., 0, 1], F[..., 0, 2]
    f10, f11, f12 = F[..., 1, 0], F[..., 1, 1], F[..., 1, 2]
    f20, f21, f22 = F[..., 2, 0], F[..., 2, 1], F[..., 2, 2]

    c00 = f11 * f22 - f12 * f21
    c01 = -(f10 * f22 - f12 * f20)
    c02 = f10 * f21 - f11 * f20
    c10 = -(f01 * f22 - f02 * f21)
    c11 = f00 * f22 - f02 * f20
    c12 = -(f00 * f21 - f01 * f20)
    c20 = f01 * f12 - f02 * f11
    c21 = -(f00 * f12 - f02 * f10)
    c22 = f00 * f11 - f01 * f10

    det = f00 * c00 + f01 * c01 + f02 * c02
    inv_det = 1.0 / det
    row0 = torch.stack([c00, c01, c02], dim=-1)
    row1 = torch.stack([c10, c11, c12], dim=-1)
    row2 = torch.stack([c20, c21, c22], dim=-1)
    F_inv_T = torch.stack([row0, row1, row2], dim=-2) * inv_det.unsqueeze(-1).unsqueeze(-1)
    return det, F_inv_T


def _solve_hex27_fem(
    node_coords: np.ndarray,
    el_nodes: np.ndarray,
    el_E_full: np.ndarray,
    fixed_dofs: list[tuple[int, int, float]],
    cfg: ExperimentConfig,
    load_steps: int = 6,
) -> FEMReferenceResult:
    """Solve 3D Q2-SRI Hex27 FEM via damped Newton-Raphson with load continuation."""
    t0 = time.perf_counter()
    n_nodes = node_coords.shape[0]
    nel = el_nodes.shape[0]

    N3, dN3_nat, w3_ref, _ = _build_hex27_basis(3)
    _, dN2_nat, w2_ref, _ = _build_hex27_basis(2)
    X_el = node_coords[el_nodes]  # (nel, 27, 3)

    def _precompute_phys_grad(dN_nat: np.ndarray, w_ref: np.ndarray):
        J = np.einsum("gan,enb->egab", dN_nat, X_el)
        detJ = np.linalg.det(J)
        J_inv = np.linalg.inv(J)
        dN_phys = np.einsum("egba,gan->egbn", J_inv, dN_nat)
        W = np.abs(detJ) * w_ref[None, :]
        return (
            torch.from_numpy(dN_phys).to(torch.float64),
            torch.from_numpy(W).to(torch.float64),
        )

    dN3_phys, W3 = _precompute_phys_grad(dN3_nat, w3_ref)
    dN2_phys, W2 = _precompute_phys_grad(dN2_nat, w2_ref)
    N3_t = torch.from_numpy(N3).to(torch.float64)
    E3_full = torch.from_numpy(el_E_full).to(torch.float64)
    total_vol = float(W3.sum().item())

    fixed_mask = np.zeros((n_nodes, 3), dtype=bool)
    fixed_vals = np.zeros((n_nodes, 3), dtype=np.float64)
    for node_id, comp, val in fixed_dofs:
        fixed_mask[node_id, comp] = True
        fixed_vals[node_id, comp] = val

    fixed_mask_flat = fixed_mask.ravel()
    fixed_vals_flat = fixed_vals.ravel()
    free_idx = np.where(~fixed_mask_flat)[0]
    n_free = len(free_idx)
    dof_map = np.full(n_nodes * 3, -1, dtype=np.int64)
    dof_map[free_idx] = np.arange(n_free)

    el_dofs = np.zeros((nel, 81), dtype=np.int64)
    for e in range(nel):
        for a in range(27):
            for c in range(3):
                el_dofs[e, 3 * a + c] = 3 * el_nodes[e, a] + c

    rows_list, cols_list, mask_list = [], [], []
    for e in range(nel):
        fd = dof_map[el_dofs[e]]
        ii, jj = np.meshgrid(fd, fd, indexing="ij")
        m = (ii >= 0) & (jj >= 0)
        rows_list.append(ii[m])
        cols_list.append(jj[m])
        mask_list.append(m)
    rows_all = np.concatenate(rows_list)
    cols_all = np.concatenate(cols_list)

    mat = cfg.material
    scale = mat.mu * max(total_vol, 1e-12)
    bf_t = (
        torch.tensor(mat.body_force, dtype=torch.float64)
        if mat.body_force is not None
        else None
    )
    eye3 = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    theta_rad = np.deg2rad(mat.fiber_angle_deg)
    a0 = torch.tensor([np.cos(theta_rad), np.sin(theta_rad), 0.0], dtype=torch.float64)

    def elem_energy_fn(u_el_flat, dN3, w3, E3, dN2, w2, bf_scale):
        u_el = u_el_flat.view(27, 3)
        grad_u3 = torch.einsum("ni,gjn->gij", u_el, dN3)
        F3 = eye3 + grad_u3
        J3, F_inv_T = _det_inv_transpose_3x3(F3)
        C3 = torch.matmul(F3.transpose(-1, -2), F3)
        I1_3 = C3[..., 0, 0] + C3[..., 1, 1] + C3[..., 2, 2]
        I1_bar = J3.pow(-2.0 / 3.0) * I1_3

        if mat.model == "neo_hookean":
            psi_dev = 0.5 * mat.mu * (I1_bar - 3.0)
        elif mat.model == "gent":
            ratio = torch.clamp((I1_bar - 3.0) / mat.im, max=0.999)
            psi_dev = -0.5 * mat.mu * mat.im * torch.log(1.0 - ratio)
        elif mat.model == "anisotropic_rivlin":
            Ca = torch.einsum("gij,j->gi", C3, a0)
            I4 = torch.einsum("gi,i->g", Ca, a0)
            psi_dev = 0.5 * mat.mu * (I1_bar - 3.0) + 0.5 * mat.mu * mat.zeta1 * (I4 - 1.0) ** 2
        else:
            raise ValueError(f"Unsupported FEM model: {mat.model}")

        e_true = torch.einsum("gij,gj->gi", F_inv_T, E3)
        psi_elec = -0.5 * mat.eps * J3 * torch.sum(e_true * e_true, dim=-1)
        e_dev_elec = torch.sum((psi_dev + psi_elec) * w3)

        if bf_t is not None:
            u_gp3 = torch.einsum("gn,ni->gi", N3_t, u_el)
            e_dev_elec = e_dev_elec - torch.sum(torch.sum(u_gp3 * (bf_t * bf_scale), dim=-1) * w3)

        grad_u2 = torch.einsum("ni,gjn->gij", u_el, dN2)
        F2 = eye3 + grad_u2
        J2, _ = _det_inv_transpose_3x3(F2)
        if mat.model == "anisotropic_rivlin":
            psi_vol = 0.5 * mat.kappa * (torch.log(J2) ** 2)
        else:
            psi_vol = 0.5 * mat.kappa * ((J2 - 1.0) ** 2)
        e_vol = torch.sum(psi_vol * w2)
        return (e_dev_elec + e_vol) / scale

    vmap_e = vmap(elem_energy_fn, in_dims=(0, 0, 0, 0, 0, 0, None))
    vmap_g = vmap(grad(elem_energy_fn), in_dims=(0, 0, 0, 0, 0, 0, None))
    vmap_h = vmap(hessian(elem_energy_fn), in_dims=(0, 0, 0, 0, 0, 0, None))

    u_global = np.zeros(n_nodes * 3, dtype=np.float64)
    e_tot, gnorm = 0.0, 0.0

    for step in range(1, load_steps + 1):
        lam = step / load_steps
        u_global[fixed_mask_flat] = fixed_vals_flat[fixed_mask_flat] * lam
        E3_cur = E3_full * lam
        bf_scale_t = torch.tensor(lam, dtype=torch.float64)
        max_it = 120 if step == load_steps else 30

        for _ in range(max_it):
            u_el_t = torch.from_numpy(u_global[el_dofs]).to(torch.float64)
            e_tot = float(vmap_e(u_el_t, dN3_phys, W3, E3_cur, dN2_phys, W2, bf_scale_t).sum().item())
            g_el = vmap_g(u_el_t, dN3_phys, W3, E3_cur, dN2_phys, W2, bf_scale_t).detach().numpy()
            g_glob = np.zeros(n_nodes * 3, dtype=np.float64)
            np.add.at(g_glob, el_dofs, g_el)
            g_free = g_glob[free_idx]
            gnorm = float(np.linalg.norm(g_free))
            if gnorm < 1e-11:
                break

            H_el = vmap_h(u_el_t, dN3_phys, W3, E3_cur, dN2_phys, W2, bf_scale_t).detach().numpy()
            vals = np.concatenate([H_el[e][mask_list[e]] for e in range(nel)])
            K = sp.csc_matrix((vals, (rows_all, cols_all)), shape=(n_free, n_free))

            du = spla.spsolve(K, -g_free)
            dot_gd = float(np.dot(g_free, du))
            if not (np.all(np.isfinite(du)) and dot_gd < 0.0):
                reg = 1e-6
                while reg < 1e2:
                    du = spla.spsolve(K + reg * sp.eye(n_free, format="csc"), -g_free)
                    dot_gd = float(np.dot(g_free, du))
                    if np.all(np.isfinite(du)) and dot_gd < 0.0:
                        break
                    reg *= 10.0

            alpha = 1.0
            for _ in range(15):
                u_try = u_global.copy()
                u_try[free_idx] += alpha * du
                u_try_el = torch.from_numpy(u_try[el_dofs]).to(torch.float64)
                e_try = float(
                    vmap_e(u_try_el, dN3_phys, W3, E3_cur, dN2_phys, W2, bf_scale_t).sum().item()
                )
                if np.isfinite(e_try) and e_try <= e_tot + 1e-4 * alpha * dot_gd:
                    u_global = u_try
                    break
                alpha *= 0.5
            else:
                u_global[free_idx] += alpha * du

    u_nodal = u_global.reshape(n_nodes, 3)
    return FEMReferenceResult(
        node_coords=node_coords,
        node_u=u_nodal,
        normalized_energy=e_tot,
        grad_norm=gnorm,
        wall_time_sec=time.perf_counter() - t0,
    )


def solve_cuboid_fem_reference(
    cfg: ExperimentConfig,
    nx_el: int = 8,
    ny_el: int = 2,
    nz_el: int = 2,
    active_mode: str = "bilayer",
) -> FEMReferenceResult:
    g = cfg.geometry
    nnx, nny, nnz = 2 * nx_el + 1, 2 * ny_el + 1, 2 * nz_el + 1
    xs = np.linspace(g.xmin, g.xmax, nnx)
    ys = np.linspace(g.ymin, g.ymax, nny)
    zs = np.linspace(g.zmin, g.zmax, nnz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    def nid(i: int, j: int, k: int) -> int:
        return (i * nny + j) * nnz + k

    el_nodes, el_E = [], []
    e_mag = cfg.material.voltage / g.zmax
    for ex in range(nx_el):
        x_mid = 0.5 * (xs[2 * ex] + xs[2 * ex + 2])
        seg_idx = min(4, int(((x_mid - g.xmin) / g.lx) * 5))
        for ey in range(ny_el):
            for ez in range(nz_el):
                z_mid = 0.5 * (zs[2 * ez] + zs[2 * ez + 2])
                nodes = [
                    nid(2 * ex + a, 2 * ey + b, 2 * ez + c)
                    for a in range(3)
                    for b in range(3)
                    for c in range(3)
                ]
                el_nodes.append(nodes)
                E_loc = np.zeros((27, 3), dtype=np.float64)
                if active_mode == "bilayer":
                    if z_mid > 0.0:
                        E_loc[:, 2] = -e_mag
                elif active_mode == "segmented":
                    if seg_idx % 2 == 0 and z_mid > 0.0:
                        E_loc[:, 2] = -e_mag
                    elif seg_idx % 2 == 1 and z_mid < 0.0:
                        E_loc[:, 2] = +e_mag
                el_E.append(E_loc)

    fixed_dofs = [
        (nid(0, j, k), comp, 0.0)
        for j in range(nny)
        for k in range(nnz)
        for comp in range(3)
    ]
    return _solve_hex27_fem(coords, np.array(el_nodes), np.array(el_E), fixed_dofs, cfg)


def solve_plate_hole_fem_reference(
    cfg: ExperimentConfig,
    ns_el: int = 4,
    na_el: int = 6,
    nz_el: int = 1,
    end_disp_x: float = 0.5,
) -> FEMReferenceResult:
    from dem_electromech.geometry.mesh import _plate_hole_map

    g = cfg.geometry
    nns, nna, nnz = 2 * ns_el + 1, 2 * na_el + 1, 2 * nz_el + 1
    ss = np.linspace(0.0, 1.0, nns)
    aa = np.linspace(0.0, 0.5 * np.pi, nna)
    zs = np.linspace(g.zmin, g.zmax, nnz)
    S, A, Z = np.meshgrid(ss, aa, zs, indexing="ij")
    X, Y, _ = _plate_hole_map(S, A, g.rmin, g.xmax)
    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    def nid(i: int, j: int, k: int) -> int:
        return (i * nna + j) * nnz + k

    el_nodes, el_E = [], []
    e_z = -cfg.material.voltage / g.lz
    for es in range(ns_el):
        for ea in range(na_el):
            for ez in range(nz_el):
                nodes = [
                    nid(2 * es + a, 2 * ea + b, 2 * ez + c)
                    for a in range(3)
                    for b in range(3)
                    for c in range(3)
                ]
                el_nodes.append(nodes)
                E_loc = np.zeros((27, 3), dtype=np.float64)
                E_loc[:, 2] = e_z
                el_E.append(E_loc)

    fixed_dofs: list[tuple[int, int, float]] = []
    for i in range(nns):
        for j in range(nna):
            for k in range(nnz):
                idx = nid(i, j, k)
                x_v, y_v, z_v = coords[idx]
                if abs(x_v) < 1e-10:
                    fixed_dofs.append((idx, 0, 0.0))
                if abs(y_v) < 1e-10:
                    fixed_dofs.append((idx, 1, 0.0))
                if abs(z_v - g.zmin) < 1e-10:
                    fixed_dofs.append((idx, 2, 0.0))
                if abs(x_v - g.xmax) < 1e-8:
                    fixed_dofs.append((idx, 0, end_disp_x))

    return _solve_hex27_fem(
        coords, np.array(el_nodes), np.array(el_E), fixed_dofs, cfg, load_steps=2
    )


@torch.no_grad()
def compute_fem_field_errors(
    model,
    trial,
    cfg: ExperimentConfig,
    fem_res: FEMReferenceResult,
) -> dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x_nodes = torch.from_numpy(fem_res.node_coords).to(device=device, dtype=dtype)
    u_raw, phi_raw = model(x_nodes)
    u_dem, _ = trial.apply(x_nodes, u_raw, phi_raw, voltage=cfg.material.voltage)
    u_dem_np = u_dem.detach().cpu().numpy()
    u_fem_np = fem_res.node_u

    diff = u_dem_np - u_fem_np
    rel_l2_pct = float(np.linalg.norm(diff) / max(np.linalg.norm(u_fem_np), 1e-12) * 100.0)
    node_err = np.linalg.norm(diff, axis=1)
    mae_mm = float(node_err.mean())
    max_node_err_mm = float(node_err.max())
    return {
        "n_nodes": int(len(u_fem_np)),
        "full_field_l2_err_pct": round(rel_l2_pct, 3),
        "mean_nodal_err_mm": round(mae_mm, 5),
        "max_nodal_err_mm": round(max_node_err_mm, 5),
    }
