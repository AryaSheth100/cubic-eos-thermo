"""Generalized two-parameter cubic equations of state (Peng-Robinson, SRK).

Every cubic in this family can be written as

    P = RT / (v - b)  -  a(T) / ((v + d1*b) (v + d2*b))

PR uses d1 = 1 + sqrt(2), d2 = 1 - sqrt(2); SRK uses d1 = 1, d2 = 0.
Writing the code once for general (d1, d2) means fugacity, departure
functions and the cubic itself are shared between both models.

Mixtures use van der Waals one-fluid mixing rules:
    a = sum_i sum_j x_i x_j sqrt(a_i a_j) (1 - k_ij)
    b = sum_i x_i b_i
"""

import math

import numpy as np

from . import components as comps

R = 8.314462618  # J/(mol K)


class CubicEOS:
    """Base class. Use :class:`PengRobinson` or :class:`SRK`."""

    d1 = d2 = omega_a = omega_b = None
    name = "cubic"

    def __init__(self, names, kij=None):
        if isinstance(names, str):
            names = [names]
        self.names = list(names)
        self.comps = comps.get(self.names)
        self.n = len(self.names)
        self.Tc = np.array([c.Tc for c in self.comps])
        self.Pc = np.array([c.Pc for c in self.comps])
        self.omega = np.array([c.omega for c in self.comps])
        self.MW = np.array([c.MW for c in self.comps])
        if kij is None:
            kij = comps.kij_matrix(self.names)
        self.kij = np.asarray(kij, dtype=float)
        self.ac = self.omega_a * R**2 * self.Tc**2 / self.Pc
        self.b_i = self.omega_b * R * self.Tc / self.Pc
        self.m = self._m(self.omega)

    # ----- pure-component parameters ---------------------------------
    def _m(self, w):
        raise NotImplementedError

    def alpha(self, T):
        """Soave-type alpha function and its temperature derivative."""
        sqrt_tr = np.sqrt(T / self.Tc)
        s = 1.0 + self.m * (1.0 - sqrt_tr)
        alpha = s * s
        dalpha = -self.m * s / np.sqrt(T * self.Tc)
        return alpha, dalpha

    def a_i(self, T):
        alpha, dalpha = self.alpha(T)
        return self.ac * alpha, self.ac * dalpha

    # ----- mixture parameters ----------------------------------------
    def mix(self, T, x):
        """Mixture a, b, da/dT and the vector sum_j x_j a_ij."""
        x = np.asarray(x, dtype=float)
        ai, dai = self.a_i(T)
        sq = np.sqrt(np.outer(ai, ai))
        aij = sq * (1.0 - self.kij)
        a = x @ aij @ x
        # d(a_ij)/dT = (1 - k_ij) * 0.5 * (sqrt(aj/ai) dai + sqrt(ai/aj) daj)
        ratio = np.sqrt(np.outer(1.0 / ai, ai))  # ratio[i, j] = sqrt(aj / ai)
        daij = 0.5 * (1.0 - self.kij) * (ratio * dai[:, None] + ratio.T * dai[None, :])
        dadT = x @ daij @ x
        b = x @ self.b_i
        sum_xa = aij @ x
        return a, b, dadT, sum_xa

    # ----- the cubic ---------------------------------------------------
    def z_roots(self, T, P, x):
        """All real, physically meaningful compressibility-factor roots (Z > B)."""
        a, b, _, _ = self.mix(T, x)
        A = a * P / (R * T) ** 2
        B = b * P / (R * T)
        return self._roots(A, B), A, B

    def _roots(self, A, B):
        u = self.d1 + self.d2
        w = self.d1 * self.d2
        coeffs = [1.0,
                  -(1.0 + B - u * B),
                  A + w * B * B - u * B - u * B * B,
                  -(A * B + w * B * B + w * B ** 3)]
        r = np.roots(coeffs)
        real = np.sort(r[np.abs(r.imag) < 1e-10].real)
        real = real[real > B]
        if real.size == 0:  # numerical edge case: fall back to largest real part
            real = np.array([max(r.real)])
        return real

    def Z(self, T, P, x, phase="stable"):
        """Compressibility factor.

        phase: 'liquid' (smallest root), 'vapor' (largest root) or 'stable'
        (the root with the lowest Gibbs energy when three roots exist).
        """
        roots, A, B = self.z_roots(T, P, x)
        if phase == "liquid":
            return roots[0]
        if phase == "vapor":
            return roots[-1]
        if roots.size == 1:
            return roots[0]
        zl, zv = roots[0], roots[-1]
        return zl if self._gres(zl, A, B) < self._gres(zv, A, B) else zv

    def _log_term(self, Z, B):
        return math.log((Z + self.d1 * B) / (Z + self.d2 * B))

    def _gres(self, Z, A, B):
        """Dimensionless residual Gibbs energy G^R / RT."""
        return (Z - 1.0 - math.log(Z - B)
                - A / (B * (self.d1 - self.d2)) * self._log_term(Z, B))

    # ----- properties --------------------------------------------------
    def ln_phi(self, T, P, x, phase="stable"):
        """Log fugacity coefficients of each component in a phase of composition x."""
        x = np.asarray(x, dtype=float)
        a, b, _, sum_xa = self.mix(T, x)
        A = a * P / (R * T) ** 2
        B = b * P / (R * T)
        Z = self.Z(T, P, x, phase)
        bb = self.b_i / b
        return (bb * (Z - 1.0) - math.log(Z - B)
                - A / (B * (self.d1 - self.d2))
                * (2.0 * sum_xa / a - bb) * self._log_term(Z, B))

    def fugacity(self, T, P, x, phase="stable"):
        x = np.asarray(x, dtype=float)
        return x * P * np.exp(self.ln_phi(T, P, x, phase))

    def residual(self, T, P, x, phase="stable"):
        """Residual (departure) properties of the mixture.

        Returns a dict with Z, molar volume v [m3/mol], and the residual
        enthalpy H^R [J/mol], entropy S^R [J/mol/K] and Gibbs energy G^R [J/mol].
        """
        x = np.asarray(x, dtype=float)
        a, b, dadT, _ = self.mix(T, x)
        A = a * P / (R * T) ** 2
        B = b * P / (R * T)
        Z = self.Z(T, P, x, phase)
        L = self._log_term(Z, B)
        dd = self.d1 - self.d2
        HR = R * T * (Z - 1.0) + (T * dadT - a) / (b * dd) * L
        SR = R * math.log(Z - B) + dadT / (b * dd) * L
        GR = R * T * self._gres(Z, A, B)
        return {"Z": Z, "v": Z * R * T / P, "HR": HR, "SR": SR, "GR": GR}

    def density(self, T, P, x, phase="stable"):
        """Mass density in kg/m3."""
        x = np.asarray(x, dtype=float)
        v = self.Z(T, P, x, phase) * R * T / P
        return (x @ self.MW) * 1e-3 / v

    # ----- pure-component saturation ------------------------------------
    def psat(self, T, i=0, tol=1e-10, maxiter=100):
        """Vapor pressure of component i from the EOS (equal-fugacity condition)."""
        if T >= self.Tc[i]:
            raise ValueError(f"T = {T} K is above Tc = {self.Tc[i]} K of {self.names[i]}")
        x = np.zeros(self.n)
        x[i] = 1.0
        w, tr = self.omega[i], T / self.Tc[i]
        P = self.Pc[i] * 10 ** (7.0 / 3.0 * (1.0 + w) * (1.0 - 1.0 / tr))  # Wilson-type guess
        for _ in range(maxiter):
            roots, _, _ = self.z_roots(T, P, x)
            if roots.size < 3:
                # Only one root: nudge P toward the three-root region.
                P *= 1.2 if roots[0] > 0.3 else 0.8
                continue
            lnphi_l = self.ln_phi(T, P, x, "liquid")[i]
            lnphi_v = self.ln_phi(T, P, x, "vapor")[i]
            P_new = P * math.exp(lnphi_l - lnphi_v)
            if abs(P_new / P - 1.0) < tol:
                return P_new
            P = P_new
        raise RuntimeError(f"psat did not converge for {self.names[i]} at {T} K")


class PengRobinson(CubicEOS):
    """Peng-Robinson (1976)."""

    name = "Peng-Robinson"
    d1 = 1.0 + math.sqrt(2.0)
    d2 = 1.0 - math.sqrt(2.0)
    omega_a = 0.45723553
    omega_b = 0.07779607

    def _m(self, w):
        # 1978 extension for heavy components (omega > 0.49)
        return np.where(w <= 0.49,
                        0.37464 + 1.54226 * w - 0.26992 * w * w,
                        0.379642 + 1.48503 * w - 0.164423 * w * w + 0.016666 * w ** 3)


class SRK(CubicEOS):
    """Soave-Redlich-Kwong (1972)."""

    name = "SRK"
    d1 = 1.0
    d2 = 0.0
    omega_a = 0.42748
    omega_b = 0.08664

    def _m(self, w):
        return 0.480 + 1.574 * w - 0.176 * w * w
