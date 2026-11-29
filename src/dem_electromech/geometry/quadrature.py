from __future__ import annotations

import numpy as np


def reference_quadrature_1d(rule: str) -> tuple[np.ndarray, np.ndarray]:
    if rule == "gauss2":
        nodes, weights = np.polynomial.legendre.leggauss(2)
        return nodes, weights
    if rule == "gauss3":
        nodes, weights = np.polynomial.legendre.leggauss(3)
        return nodes, weights
    if rule == "trapezoidal":
        nodes = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        weights = np.array([0.5, 1.0, 0.5], dtype=np.float64)
        return nodes, weights
    if rule == "simpson":
        nodes = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        weights = np.array([1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        return nodes, weights
    raise ValueError(f"Unknown quadrature rule: {rule!r}")
