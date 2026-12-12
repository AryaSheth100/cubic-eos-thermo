import math

import numpy as np
import pytest

from cubiceos import (PengRobinson, SRK, R, pt_flash, stability, bubble_p, dew_p,
                      bubble_t, dew_t, phase_envelope, rachford_rice)

GAS = ["methane", "ethane", "propane", "n-butane", "n-pentane", "co2", "nitrogen"]
Z_GAS = np.array([0.80, 0.07, 0.04, 0.03, 0.02, 0.03, 0.01])


@pytest.fixture(params=[PengRobinson, SRK], ids=["PR", "SRK"])
def eos_cls(request):
    return request.param


# ---------------------------------------------------------------- pure fluids
def test_propane_vapor_pressure_matches_nist():
    # NIST WebBook: propane saturation pressure at 300 K is 9.98 bar.
    assert PengRobinson("propane").psat(300.0) / 1e5 == pytest.approx(9.98, rel=0.01)


def test_ideal_gas_limit(eos_cls):
    eos = eos_cls("nitrogen")
    assert eos.Z(300.0, 100.0, [1.0]) == pytest.approx(1.0, abs=1e-4)


def test_psat_gives_equal_fugacity(eos_cls):
    eos = eos_cls("n-hexane")
    T = 400.0
    P = eos.psat(T)
    fl = eos.fugacity(T, P, [1.0], "liquid")[0]
    fv = eos.fugacity(T, P, [1.0], "vapor")[0]
    assert fl == pytest.approx(fv, rel=1e-8)


# ------------------------------------------------- thermodynamic consistency
def _gres_rt(eos, T, P, x, phase):
    return eos.residual(T, P, x, phase)["GR"] / (R * T)


@pytest.mark.parametrize("phase", ["liquid", "vapor"])
def test_sum_x_lnphi_equals_gres(eos_cls, phase):
    eos = eos_cls(["methane", "propane", "co2"])
    x = np.array([0.5, 0.3, 0.2])
    T, P = 250.0, 30e5
    lhs = x @ eos.ln_phi(T, P, x, phase)
    assert lhs == pytest.approx(_gres_rt(eos, T, P, x, phase), abs=1e-10)


def test_lnphi_is_partial_molar_gres(eos_cls):
    """ln phi_i = d(n G^R/RT)/dn_i at constant T, P (checked by finite differences)."""
    eos = eos_cls(["methane", "n-butane", "co2"])
    T, P = 300.0, 50e5
    n = np.array([0.6, 0.25, 0.15])
    lnphi = eos.ln_phi(T, P, n / n.sum(), "vapor")
    h = 1e-6
    for i in range(3):
        up, dn = n.copy(), n.copy()
        up[i] += h
        dn[i] -= h
        g = lambda m: m.sum() * _gres_rt(eos, T, P, m / m.sum(), "vapor")
        assert (g(up) - g(dn)) / (2 * h) == pytest.approx(lnphi[i], abs=1e-6)


def test_enthalpy_departure_gibbs_helmholtz(eos_cls):
    """H^R = -R T^2 d(G^R/RT)/dT at constant P and composition."""
    eos = eos_cls(["ethane", "propane"])
    x = [0.4, 0.6]
    T, P, h = 280.0, 20e5, 1e-3
    dgdT = (_gres_rt(eos, T + h, P, x, "liquid") - _gres_rt(eos, T - h, P, x, "liquid")) / (2 * h)
    assert eos.residual(T, P, x, "liquid")["HR"] == pytest.approx(-R * T * T * dgdT, rel=1e-6)


def test_entropy_departure(eos_cls):
    eos = eos_cls("co2")
    r = eos.residual(280.0, 40e5, [1.0])
    assert r["SR"] == pytest.approx((r["HR"] - r["GR"]) / 280.0, rel=1e-10)


# ----------------------------------------------------------- phase equilibria
def test_rachford_rice_root():
    z = np.array([0.3, 0.4, 0.3])
    K = np.array([3.0, 1.1, 0.2])
    b = rachford_rice(z, K)
    assert np.sum(z * (K - 1) / (1 + b * (K - 1))) == pytest.approx(0.0, abs=1e-12)
    assert 0 < b < 1


def test_flash_equilibrium_and_mass_balance():
    eos = PengRobinson(GAS)
    r = pt_flash(eos, 220.0, 40e5, Z_GAS)
    assert r.phases == 2 and 0 < r.beta < 1
    np.testing.assert_allclose(r.beta * r.y + (1 - r.beta) * r.x, Z_GAS, atol=1e-10)
    fl = eos.fugacity(r.T, r.P, r.x, "liquid")
    fv = eos.fugacity(r.T, r.P, r.y, "vapor")
    np.testing.assert_allclose(fl, fv, rtol=1e-5)


def test_single_phase_gas_is_stable():
    eos = PengRobinson(GAS)
    assert stability(eos, 320.0, 40e5, Z_GAS).stable
    assert pt_flash(eos, 320.0, 40e5, Z_GAS).phases == 1


def test_bubble_and_dew_points_bracket_two_phase_region():
    eos = PengRobinson(["benzene", "toluene"])
    z = [0.5, 0.5]
    Tb = bubble_t(eos, 101325.0, z)
    Td = dew_t(eos, 101325.0, z)
    assert Tb < Td
    assert 360 < Tb < 370  # benzene/toluene 50/50 boils near 92 C at 1 atm
    mid = pt_flash(eos, 0.5 * (Tb + Td), 101325.0, z)
    assert mid.phases == 2
    assert bubble_p(eos, Tb, z)[0] == pytest.approx(101325.0, rel=1e-6)
    assert dew_p(eos, Td, z)[0] == pytest.approx(101325.0, rel=1e-6)


def test_phase_envelope_passes_through_critical_point():
    eos = PengRobinson(GAS)
    env = phase_envelope(eos, Z_GAS, P_start=1e5)
    assert env["critical"] is not None
    Tc, Pc = env["critical"]
    assert len(env["bubble"]) > 10 and len(env["dew"]) > 10
    # cricondenbar and cricondentherm sit above / right of the critical point
    assert env["P"].max() >= Pc and env["T"].max() >= Tc
    # A point well inside the envelope splits into two phases
    T_in = 0.5 * (Tc + env["T"].max())
    assert pt_flash(eos, T_in, 30e5, Z_GAS).phases == 2
