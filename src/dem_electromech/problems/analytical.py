from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def gent_cube_voltage(
    lam: np.ndarray | float,
    thickness: float,
    mu: float,
    eps: float,
    im: float,
) -> np.ndarray | float:
    lam_arr = np.asarray(lam, dtype=np.float64)
    num = (1.0 - lam_arr ** (-6.0)) * (lam_arr ** (-2.0))
    den = 1.0 - (2.0 * (lam_arr**2) + lam_arr ** (-4.0) - 3.0) / im
    dimless = np.sqrt(np.maximum(num / den, 0.0))
    res = dimless * thickness * np.sqrt(mu / eps)
    return float(res) if np.ndim(lam) == 0 else res


def gent_cube_stretch(
    voltage: float,
    thickness: float,
    mu: float,
    eps: float,
    im: float,
) -> float:
    if voltage <= 0.0:
        return 1.0
    # Upper locking limit where 2*lam^2 + lam^-4 - 3 = Im
    lam_lock = brentq(lambda lam: 2.0 * lam**2 + lam ** (-4.0) - 3.0 - im, 1.0 + 1e-9, 100.0)
    # Find the local peak (pull-in) if one exists before locking
    grid = np.linspace(1.0 + 1e-6, lam_lock - 1e-4, 2000)
    vals = np.asarray(gent_cube_voltage(grid, thickness, mu, eps, im))
    # Search first crossing on the ascending branch
    idx = np.where(vals >= voltage)[0]
    if len(idx) == 0:
        raise ValueError(f"Voltage {voltage} exceeds stable branch max {vals.max():.4f}")
    hi = float(grid[idx[0]])
    lo = float(grid[max(idx[0] - 1, 0)])
    return float(
        brentq(lambda lam: float(gent_cube_voltage(lam, thickness, mu, eps, im)) - voltage, lo, hi)
    )


def neohookean_slab_voltage(
    lam_z: np.ndarray | float,
    thickness: float,
    mu: float,
    eps: float,
) -> np.ndarray | float:
    lz = np.asarray(lam_z, dtype=np.float64)
    val = thickness * np.sqrt(mu / eps) * np.sqrt(np.maximum(lz - lz**4, 0.0))
    return float(val) if np.ndim(lam_z) == 0 else val


def neohookean_pull_in_critical(
    thickness: float,
    mu: float,
    eps: float,
) -> tuple[float, float]:
    lam_z_c = 0.25 ** (1.0 / 3.0)
    v_c = float(neohookean_slab_voltage(lam_z_c, thickness, mu, eps))
    return lam_z_c, v_c


def neohookean_slab_stretch(
    voltage: float,
    thickness: float,
    mu: float,
    eps: float,
) -> float:
    if voltage <= 0.0:
        return 1.0
    lam_z_c, v_c = neohookean_pull_in_critical(thickness, mu, eps)
    if voltage > v_c:
        raise ValueError(f"Voltage {voltage:.4f} exceeds critical pull-in voltage {v_c:.4f}")
    return float(
        brentq(
            lambda lz: float(neohookean_slab_voltage(lz, thickness, mu, eps)) - voltage,
            lam_z_c,
            1.0,
        )
    )


def thin_shell_neohookean_voltage(
    lam: np.ndarray | float,
    thickness: float,
    mu: float,
    eps: float,
) -> np.ndarray | float:
    lam_arr = np.asarray(lam, dtype=np.float64)
    val = thickness * np.sqrt(mu / eps) * np.sqrt(np.maximum(lam_arr ** (-2.0) - lam_arr ** (-8.0), 0.0))
    return float(val) if np.ndim(lam) == 0 else val


def thin_shell_neohookean_stretch(
    voltage: float,
    thickness: float,
    mu: float,
    eps: float,
) -> float:
    if voltage <= 0.0:
        return 1.0
    # Pull-in critical stretch: d/dlam(lam^-2 - lam^-8) = 0 => lam_c = 4^(1/6) ~ 1.2599
    lam_c = 4.0 ** (1.0 / 6.0)
    v_c = float(thin_shell_neohookean_voltage(lam_c, thickness, mu, eps))
    if voltage > v_c:
        raise ValueError(f"Voltage {voltage:.4f} exceeds thin-shell pull-in voltage {v_c:.4f}")
    return float(
        brentq(
            lambda lam: float(thin_shell_neohookean_voltage(lam, thickness, mu, eps)) - voltage,
            1.0,
            lam_c,
        )
    )
