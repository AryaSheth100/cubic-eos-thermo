"""Pure-component constants used by the cubic equations of state.

Critical properties and acentric factors are the values tabulated in
Smith, Van Ness & Abbott, *Introduction to Chemical Engineering
Thermodynamics*, Appendix B. Units: Tc in K, Pc in Pa, MW in g/mol.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    name: str
    Tc: float      # critical temperature, K
    Pc: float      # critical pressure, Pa
    omega: float   # acentric factor
    MW: float      # molar mass, g/mol


_BAR = 1e5

_DATA = {
    #               Tc [K]   Pc [bar] omega    MW
    "hydrogen":    (33.19,   13.13,  -0.216,   2.016),
    "nitrogen":    (126.20,  34.00,   0.038,  28.014),
    "co2":         (304.20,  73.83,   0.224,  44.010),
    "h2s":         (373.50,  89.63,   0.094,  34.082),
    "methane":     (190.60,  45.99,   0.012,  16.043),
    "ethane":      (305.30,  48.72,   0.100,  30.070),
    "ethylene":    (282.30,  50.40,   0.087,  28.054),
    "propane":     (369.80,  42.48,   0.152,  44.097),
    "propylene":   (365.60,  46.65,   0.140,  42.081),
    "isobutane":   (408.10,  36.48,   0.181,  58.123),
    "n-butane":    (425.10,  37.96,   0.200,  58.123),
    "n-pentane":   (469.70,  33.70,   0.252,  72.150),
    "n-hexane":    (507.60,  30.25,   0.301,  86.177),
    "n-heptane":   (540.20,  27.40,   0.350, 100.204),
    "n-octane":    (568.70,  24.90,   0.400, 114.231),
    "benzene":     (562.20,  48.98,   0.210,  78.114),
    "toluene":     (591.80,  41.06,   0.262,  92.141),
    "methanol":    (512.60,  80.97,   0.564,  32.042),
    "ethanol":     (513.90,  61.48,   0.645,  46.069),
    "water":       (647.10, 220.55,   0.345,  18.015),
    "ammonia":     (405.70, 112.80,   0.253,  17.031),
}

COMPONENTS = {
    name: Component(name, Tc, Pc * _BAR, omega, MW)
    for name, (Tc, Pc, omega, MW) in _DATA.items()
}

# Typical Peng-Robinson binary interaction parameters from the literature.
# Pairs not listed default to 0, which is a good approximation for
# hydrocarbon/hydrocarbon pairs of similar size.
KIJ_PR = {
    frozenset(("methane", "co2")): 0.100,
    frozenset(("ethane", "co2")): 0.130,
    frozenset(("propane", "co2")): 0.135,
    frozenset(("n-butane", "co2")): 0.130,
    frozenset(("n-pentane", "co2")): 0.125,
    frozenset(("methane", "nitrogen")): 0.030,
    frozenset(("ethane", "nitrogen")): 0.050,
    frozenset(("propane", "nitrogen")): 0.080,
    frozenset(("nitrogen", "co2")): -0.020,
    frozenset(("methane", "h2s")): 0.080,
    frozenset(("co2", "h2s")): 0.100,
}


def get(names):
    """Return a list of Component objects for the given names."""
    missing = [n for n in names if n not in COMPONENTS]
    if missing:
        raise KeyError(f"unknown component(s): {', '.join(missing)}. "
                       f"Available: {', '.join(sorted(COMPONENTS))}")
    return [COMPONENTS[n] for n in names]


def kij_matrix(names, table=KIJ_PR):
    """Symmetric binary interaction matrix for the given component names."""
    n = len(names)
    k = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                k[i][j] = table.get(frozenset((names[i], names[j])), 0.0)
    return k
