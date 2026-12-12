"""Phase equilibrium with a cubic EOS: stability analysis, PT flash,
bubble/dew points and phase-envelope tracing.

The flash follows Michelsen's two-step approach:

1. **Stability test** (tangent-plane distance). Is the feed, as a single
   phase, stable? If a trial phase with a negative tangent-plane distance
   exists, the feed will split.
2. **Phase split** by successive substitution on the K-values, with the
   Rachford-Rice equation solved for the vapor fraction at each step.

Running the stability test first is what makes the flash robust: plain
successive substitution happily converges to the trivial solution (x = y)
near phase boundaries, and the stability test catches those cases.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

TINY = 1e-300


def wilson_k(eos, T, P):
    """Wilson's correlation: a good initial guess for K-values."""
    return eos.Pc / P * np.exp(5.373 * (1.0 + eos.omega) * (1.0 - eos.Tc / T))


def rachford_rice(z, K):
    """Solve sum z_i (K_i - 1) / (1 + beta (K_i - 1)) = 0 for beta.

    beta is searched in the full interval where all phase compositions stay
    positive, so it can come out below 0 or above 1 ("negative flash").
    That tells the caller the feed is single-phase at these K-values.
    """
    z = np.asarray(z, dtype=float)
    K = np.asarray(K, dtype=float)
    Km1 = K - 1.0
    if K.max() <= 1.0:
        return -np.inf  # everything prefers the liquid
    if K.min() >= 1.0:
        return np.inf   # everything prefers the vapor
    lo = 1.0 / (1.0 - K.max())
    hi = 1.0 / (1.0 - K.min())
    eps = 1e-12 * (hi - lo)

    def f(beta):
        return np.sum(z * Km1 / (1.0 + beta * Km1))

    return brentq(f, lo + eps, hi - eps, xtol=1e-14, maxiter=500)


# ---------------------------------------------------------------------
# Stability analysis
# ---------------------------------------------------------------------
@dataclass
class StabilityResult:
    stable: bool
    tpd: float                    # minimum tangent-plane distance found
    trial: np.ndarray = None      # composition of the most unstable trial phase
    kind: str = ""                # 'vapor-like' or 'liquid-like'


def stability(eos, T, P, z, tol=1e-10, maxiter=500):
    """Michelsen tangent-plane stability test with vapor- and liquid-like trials."""
    z = np.asarray(z, dtype=float)
    d = np.log(np.maximum(z, TINY)) + eos.ln_phi(T, P, z)
    Kw = wilson_k(eos, T, P)
    best = StabilityResult(True, 0.0)
    for kind, W in (("vapor-like", z * Kw), ("liquid-like", z / Kw)):
        lnW = np.log(np.maximum(W, TINY))
        for _ in range(maxiter):
            W = np.exp(lnW)
            w = W / W.sum()
            lnW_new = d - eos.ln_phi(T, P, w)
            if np.max(np.abs(lnW_new - lnW)) < tol:
                lnW = lnW_new
                break
            lnW = lnW_new
        W = np.exp(lnW)
        w = W / W.sum()
        trivial = np.max(np.abs(w - z)) < 1e-6
        tm = 1.0 + np.sum(W * (lnW + eos.ln_phi(T, P, w) - d - 1.0))
        if not trivial and tm < best.tpd - 1e-10:
            best = StabilityResult(False, tm, w, kind)
    return best


# ---------------------------------------------------------------------
# PT flash
# ---------------------------------------------------------------------
@dataclass
class FlashResult:
    T: float
    P: float
    beta: float                   # vapor mole fraction
    x: np.ndarray                 # liquid composition
    y: np.ndarray                 # vapor composition
    K: np.ndarray = field(default=None)
    phases: int = 2
    iterations: int = 0

    def __repr__(self):
        names = lambda a: "[" + ", ".join(f"{v:.4f}" for v in a) + "]"
        return (f"FlashResult(T={self.T:.2f} K, P={self.P / 1e5:.3f} bar, "
                f"beta={self.beta:.5f}, phases={self.phases}, x={names(self.x)}, y={names(self.y)})")


def pt_flash(eos, T, P, z, tol=1e-12, maxiter=2000):
    """Isothermal two-phase flash at given T [K] and P [Pa]."""
    z = np.asarray(z, dtype=float)
    z = z / z.sum()
    stab = stability(eos, T, P, z)
    if stab.stable:
        return _single_phase(eos, T, P, z)

    w = stab.trial
    K = w / z if stab.kind == "vapor-like" else z / w
    K = np.where(np.isfinite(K) & (K > 0), K, wilson_k(eos, T, P))

    for it in range(1, maxiter + 1):
        beta = rachford_rice(z, K)
        if not np.isfinite(beta):
            return _single_phase(eos, T, P, z)
        x = z / (1.0 + beta * (K - 1.0))
        y = K * x
        x /= x.sum()
        y /= y.sum()
        lnphi_l = eos.ln_phi(T, P, x, "liquid")
        lnphi_v = eos.ln_phi(T, P, y, "vapor")
        K_new = np.exp(lnphi_l - lnphi_v)
        err = np.sum((np.log(K_new) - np.log(K)) ** 2)
        K = K_new
        if err < tol:
            break
    else:
        raise RuntimeError("PT flash did not converge")

    beta = rachford_rice(z, K)
    if not (0.0 < beta < 1.0) or np.max(np.abs(np.log(K))) < 1e-5:
        return _single_phase(eos, T, P, z)
    x = z / (1.0 + beta * (K - 1.0))
    y = K * x
    return FlashResult(T, P, beta, x / x.sum(), y / y.sum(), K, 2, it)


def _single_phase(eos, T, P, z):
    Z = eos.Z(T, P, z)
    zl = eos.Z(T, P, z, "liquid")
    zv = eos.Z(T, P, z, "vapor")
    # Label the phase: if the stable root is the vapor root (and roots differ),
    # or the fluid is supercritical-like, call it vapor.
    is_vapor = (abs(Z - zv) < 1e-12 and abs(zl - zv) > 1e-8) or Z > 0.3
    beta = 1.0 if is_vapor else 0.0
    return FlashResult(T, P, beta, z.copy(), z.copy(), np.ones_like(z), 1, 0)


# ---------------------------------------------------------------------
# Saturation points
# ---------------------------------------------------------------------
def bubble_p(eos, T, z, P0=None, K0=None, tol=1e-10, maxiter=3000):
    """Bubble-point pressure [Pa] and incipient vapor composition at temperature T."""
    z = np.asarray(z, dtype=float)
    z = z / z.sum()
    if P0 is None:
        P0 = float(np.sum(z * wilson_k(eos, T, 1.0)))
    P = P0
    K = wilson_k(eos, T, P) if K0 is None else np.asarray(K0, dtype=float)
    for _ in range(maxiter):
        y = z * K
        S = y.sum()
        y /= S
        K = np.exp(eos.ln_phi(T, P, z, "liquid") - eos.ln_phi(T, P, y, "vapor"))
        S = np.sum(z * K)
        P_new = P * S
        if np.max(np.abs(np.log(K))) < 1e-4:
            raise RuntimeError("bubble_p converged to the trivial solution (near critical point?)")
        if abs(S - 1.0) < tol:
            return P_new, z * K / S, K
        P = P_new
    raise RuntimeError("bubble_p did not converge")


def dew_p(eos, T, z, P0=None, K0=None, tol=1e-10, maxiter=3000):
    """Dew-point pressure [Pa] and incipient liquid composition at temperature T."""
    z = np.asarray(z, dtype=float)
    z = z / z.sum()
    if P0 is None:
        P0 = 1.0 / float(np.sum(z / wilson_k(eos, T, 1.0)))
    P = P0
    K = wilson_k(eos, T, P) if K0 is None else np.asarray(K0, dtype=float)
    for _ in range(maxiter):
        x = z / K
        x /= x.sum()
        K = np.exp(eos.ln_phi(T, P, x, "liquid") - eos.ln_phi(T, P, z, "vapor"))
        S = np.sum(z / K)
        P_new = P / S
        if np.max(np.abs(np.log(K))) < 1e-4:
            raise RuntimeError("dew_p converged to the trivial solution (near critical point?)")
        if abs(S - 1.0) < tol:
            x = z / K
            return P_new, x / x.sum(), K
        P = P_new
    raise RuntimeError("dew_p did not converge")


def _solve_T(fun, T0, tol=1e-9, maxiter=100):
    """Safeguarded secant iteration on T for fun(T) = 0.

    If fun cannot be evaluated at a trial T (e.g. a dew point does not
    exist above the cricondentherm), the step is halved back toward the
    last good point instead of giving up.
    """
    def safe(T):
        try:
            v = fun(T)
            return v if np.isfinite(v) else None
        except (RuntimeError, ValueError, FloatingPointError, ZeroDivisionError):
            return None

    f0 = safe(T0)
    if f0 is None:
        raise RuntimeError("cannot evaluate saturation condition at initial T")
    T1, f1 = None, None
    for dT in (-0.002 * T0, 0.002 * T0, -0.0005 * T0, 0.0005 * T0):
        f1 = safe(T0 + dT)
        if f1 is not None:
            T1 = T0 + dT
            break
    if T1 is None:
        raise RuntimeError("cannot start temperature iteration")
    for _ in range(maxiter):
        if f1 == f0:
            break
        step = -f1 * (T1 - T0) / (f1 - f0)
        step = max(min(step, 0.1 * T1), -0.1 * T1)  # damp big jumps
        for _ in range(30):
            f2 = safe(T1 + step)
            if f2 is not None:
                break
            step *= 0.5
        else:
            raise RuntimeError("temperature iteration left the two-phase region")
        T0, f0 = T1, f1
        T1, f1 = T1 + step, f2
        if abs(T1 - T0) < tol * T1:
            return T1
    raise RuntimeError("temperature iteration did not converge")


def _wilson_T(eos, P, z, kind):
    def f(T):
        K = wilson_k(eos, T, P)
        return np.sum(z * K) - 1.0 if kind == "bubble" else np.sum(z / K) - 1.0
    return brentq(f, 30.0, 2000.0)


def _sat_t(eos, P, z, kind, T0=None, K0=None):
    fn = bubble_p if kind == "bubble" else dew_p
    state = {"K": K0}

    def g(T):
        Psat, _, K = fn(eos, T, z, P0=P, K0=state["K"])
        state["K"] = K
        return np.log(Psat / P)

    T = _solve_T(g, T0 if T0 is not None else _wilson_T(eos, P, z, kind))
    return T, state["K"]


def bubble_t(eos, P, z, T0=None):
    """Bubble-point temperature [K] at pressure P [Pa]."""
    z = np.asarray(z, dtype=float) / np.sum(z)
    return _sat_t(eos, P, z, "bubble", T0)[0]


def dew_t(eos, P, z, T0=None):
    """Dew-point temperature [K] at pressure P [Pa]."""
    z = np.asarray(z, dtype=float) / np.sum(z)
    return _sat_t(eos, P, z, "dew", T0)[0]


def phase_envelope(eos, z, P_start=1e5, P_stop=None, max_points=600, ds=0.05):
    """Trace the complete phase envelope with Michelsen's continuation method.

    Unknowns are X = [ln K_1 .. ln K_n, ln T, ln P] for a feed z that is all
    in one phase (vapor fraction fixed at 0). The n + 1 equations are equal
    fugacity, ln K_i + ln phi_i(y) - ln phi_i(z) = 0, and sum z_i (K_i - 1) = 0.
    One extra equation fixes a *specification variable* X_s = S.

    After every converged point the sensitivity dX/dS is computed from the
    Jacobian, the variable that is changing fastest becomes the next
    specification, and the next point is predicted by extrapolation. Because
    the spec variable is switched automatically (from ln P on the bubble
    curve, to ln K near the critical point, to ln T or ln P on the dew curve)
    the trace runs straight through the cricondenbar, the critical point and
    the cricondentherm, where solving for P(T) or T(P) alone breaks down.

    Returns a dict with:
      'T', 'P'      arrays along the whole trace (bubble side first)
      'bubble', 'dew'   (m, 2) arrays of (T, P) split at the critical point
      'critical'    (T, P) estimate where all ln K cross zero, or None
    """
    z = np.asarray(z, dtype=float) / np.sum(z)
    n = eos.n
    if P_stop is None:
        P_stop = P_start

    # Starting point: bubble point at P_start by successive substitution.
    T0, K0 = _sat_t(eos, P_start, z, "bubble")
    X = np.concatenate([np.log(K0), [np.log(T0), np.log(P_start)]])

    def residual(X, s_idx, S):
        K = np.exp(X[:n])
        T, P = np.exp(X[n]), np.exp(X[n + 1])
        y = K * z
        F = np.empty(n + 2)
        F[:n] = X[:n] + eos.ln_phi(T, P, y / y.sum()) - eos.ln_phi(T, P, z)
        F[n] = np.sum(y - z)
        F[n + 1] = X[s_idx] - S
        return F

    def jacobian(X, s_idx, S, F0):
        J = np.empty((n + 2, n + 2))
        for k in range(n + 2):
            h = 1e-7 * max(1.0, abs(X[k]))
            Xp = X.copy()
            Xp[k] += h
            J[:, k] = (residual(Xp, s_idx, S) - F0) / h
        return J

    def newton(X, s_idx, S):
        it = 0
        with np.errstate(all="ignore"):
            try:
                for it in range(1, 16):
                    F = residual(X, s_idx, S)
                    if not np.all(np.isfinite(F)):
                        return None, it
                    J = jacobian(X, s_idx, S, F)
                    dX = np.linalg.solve(J, -F)
                    big = np.max(np.abs(dX))
                    if big > 1.0:            # damp wild Newton steps
                        dX *= 1.0 / big
                    X = X + dX
                    # The finite-difference Jacobian limits how small dX can get,
                    # so also accept a point once the residual itself is tiny.
                    if big < 1e-8 or np.max(np.abs(F)) < 1e-11:
                        return X, it
            except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError):
                return None, it
        return None, it

    s_idx = n + 1                    # start by specifying ln P
    X, _ = newton(X, s_idx, X[s_idx])
    if X is None:
        raise RuntimeError("could not converge the first envelope point")
    points = [X.copy()]
    tangent = None
    step = ds

    while len(points) < max_points:
        # Sensitivity of all variables to the current specification.
        F = residual(X, s_idx, X[s_idx])
        J = jacobian(X, s_idx, X[s_idx], F)
        rhs = np.zeros(n + 2)
        rhs[-1] = 1.0
        dXdS = np.linalg.solve(J, rhs)
        # Switch to the fastest-changing variable as the new specification
        # and rescale the sensitivities so they are with respect to it.
        s_idx = int(np.argmax(np.abs(dXdS)))
        dXdS = dXdS / dXdS[s_idx]
        # Orient the tangent so we keep moving the same way along the curve.
        t = dXdS / np.linalg.norm(dXdS)
        if tangent is None:
            if t[n + 1] < 0:          # start by going up in pressure
                t = -t
        elif t @ tangent < 0:
            t = -t
        direction = np.sign(t[s_idx])

        dS = direction * step
        crossing = False
        if s_idx < n and abs(X[s_idx]) < 0.05 and np.sign(X[s_idx] + dS) != np.sign(X[s_idx]):
            # Near the critical point every ln K -> 0 and Newton is drawn to
            # the trivial solution K = 1. Jump across it symmetrically.
            dS = direction * max(step, 2.0 * abs(X[s_idx]))
            crossing = True
        guess = X + dXdS * dS
        X_new, iters = newton(guess, s_idx, X[s_idx] + dS)
        if X_new is not None and np.max(np.abs(X_new[:n])) < 1e-4:
            X_new = None              # converged to the trivial solution
        if X_new is None:
            step *= 0.5
            if step < 1e-4:
                break
            continue
        X = X_new
        tangent = t
        points.append(X.copy())
        step = min(step * (1.5 if iters <= 3 else 1.0), 2 * ds)
        if not crossing and np.exp(X[n + 1]) < P_stop and len(points) > 5 and t[n + 1] < 0:
            break

    pts = np.array(points)
    T = np.exp(pts[:, n])
    P = np.exp(pts[:, n + 1])
    lnK = pts[:, :n]
    # The critical point is where every ln K changes sign at once.
    crit, split = None, len(pts)
    ref = np.argmax(np.abs(lnK[0]))
    sign = np.sign(lnK[:, ref])
    flips = np.where(sign[:-1] != sign[1:])[0]
    if flips.size:
        i = flips[0]
        w = lnK[i, ref] / (lnK[i, ref] - lnK[i + 1, ref])
        crit = (T[i] + w * (T[i + 1] - T[i]), P[i] + w * (P[i + 1] - P[i]))
        split = i + 1
    return {
        "T": T,
        "P": P,
        "bubble": np.column_stack([T[:split], P[:split]]),
        "dew": np.column_stack([T[split:], P[split:]]),
        "critical": crit,
    }
