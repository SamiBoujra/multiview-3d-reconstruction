"""Brown-Conrady (radial-tangential) lens distortion on normalised coordinates.

Model (``x, y`` undistorted normalised coordinates, ``r^2 = x^2 + y^2``)::

    radial = 1 + k1 r^2 + k2 r^4 + k3 r^6
    x_d = x radial + 2 p1 x y + p2 (r^2 + 2 x^2)
    y_d = y radial + p1 (r^2 + 2 y^2) + 2 p2 x y

Coefficient order is ``(k1, k2, p1, p2, k3)``: OpenCV's 5-element
``distCoeffs`` and COLMAP's ``OPENCV`` model (k1 k2 p1 p2, k3 = 0). The order
and the formula are verified numerically against ``cv2.projectPoints`` and
``cv2.undistortPoints`` in ``tests/unit/test_distortion.py``.

Validity: for strong barrel distortion (``k1 < 0``) the radial map stops being
monotonic at large ``r``; points beyond that radius fold back. Undistortion
reports such failures through its ``converged`` mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ORDER = ("k1", "k2", "p1", "p2", "k3")


@dataclass(frozen=True)
class BrownConrady:
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @classmethod
    def from_array(cls, coeffs) -> "BrownConrady":
        c = [float(v) for v in np.ravel(coeffs)]
        if len(c) == 4:
            c.append(0.0)
        if len(c) != 5:
            raise ValueError("expected 4 or 5 coefficients in the order (k1, k2, p1, p2[, k3])")
        return cls(*c)

    def as_array(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3])

    @property
    def is_identity(self) -> bool:
        return not np.any(self.as_array())

    # ------------------------------------------------------------------ forward
    def distort(self, xn: np.ndarray) -> np.ndarray:
        xn = np.asarray(xn, dtype=np.float64)
        x, y = xn[..., 0], xn[..., 1]
        r2 = x * x + y * y
        radial = 1.0 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        xd = x * radial + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
        yd = y * radial + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
        return np.stack([xd, yd], axis=-1)

    def jacobian(self, xn: np.ndarray) -> np.ndarray:
        """``d x_d / d x_n``, shape (..., 2, 2). The matrix is symmetric for this model."""
        xn = np.asarray(xn, dtype=np.float64)
        x, y = xn[..., 0], xn[..., 1]
        r2 = x * x + y * y
        radial = 1.0 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        g = self.k1 + r2 * (2.0 * self.k2 + 3.0 * self.k3 * r2)  # d radial / d r^2
        J = np.empty(xn.shape[:-1] + (2, 2))
        J[..., 0, 0] = radial + 2.0 * x * x * g + 2.0 * self.p1 * y + 6.0 * self.p2 * x
        J[..., 0, 1] = 2.0 * x * y * g + 2.0 * self.p1 * x + 2.0 * self.p2 * y
        J[..., 1, 0] = J[..., 0, 1]
        J[..., 1, 1] = radial + 2.0 * y * y * g + 6.0 * self.p1 * y + 2.0 * self.p2 * x
        return J

    def jacobian_params(self, xn: np.ndarray) -> np.ndarray:
        """``d x_d / d (k1, k2, p1, p2, k3)``, shape (..., 2, 5)."""
        xn = np.asarray(xn, dtype=np.float64)
        x, y = xn[..., 0], xn[..., 1]
        r2 = x * x + y * y
        J = np.empty(xn.shape[:-1] + (2, 5))
        J[..., 0, 0], J[..., 1, 0] = x * r2, y * r2
        J[..., 0, 1], J[..., 1, 1] = x * r2**2, y * r2**2
        J[..., 0, 2], J[..., 1, 2] = 2.0 * x * y, r2 + 2.0 * y * y
        J[..., 0, 3], J[..., 1, 3] = r2 + 2.0 * x * x, 2.0 * x * y
        J[..., 0, 4], J[..., 1, 4] = x * r2**3, y * r2**3
        return J

    # ------------------------------------------------------------------ inverse
    def undistort(self, xd: np.ndarray, max_iter: int = 30, tol: float = 1e-14) -> tuple[np.ndarray, np.ndarray]:
        """Invert :meth:`distort` with Newton's method (2x2 analytic Jacobian).

        Returns ``(xn, converged)``. ``tol`` is the residual ``|distort(xn) - xd|``
        in normalised units (1e-14 corresponds to ~1e-11 px at f = 800 px).
        Starts from ``xn = xd``; quadratic convergence for moderate distortion.
        """
        xd = np.asarray(xd, dtype=np.float64)
        if self.is_identity:
            return xd.copy(), np.ones(xd.shape[:-1], dtype=bool)
        x = xd.copy()
        for _ in range(max_iter):
            res = self.distort(x) - xd
            if np.all(np.abs(res) <= tol * (1.0 + np.abs(xd))):
                break
            J = self.jacobian(x)
            # Closed-form 2x2 solve (much faster than a batched LAPACK call).
            det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
            dx = (J[..., 1, 1] * res[..., 0] - J[..., 0, 1] * res[..., 1]) / det
            dy = (J[..., 0, 0] * res[..., 1] - J[..., 1, 0] * res[..., 0]) / det
            x = x - np.stack([dx, dy], axis=-1)
        res = self.distort(x) - xd
        converged = np.all(np.abs(res) <= 1e3 * tol * (1.0 + np.abs(xd)), axis=-1) & np.all(np.isfinite(x), axis=-1)
        return x, converged
