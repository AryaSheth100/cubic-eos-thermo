"""Command-line flash calculator.

    python -m cubiceos flash  -T 220 -P 40 methane=0.8 ethane=0.1 propane=0.1
    python -m cubiceos bubble -P 1.01325 benzene=0.5 toluene=0.5
    python -m cubiceos psat   -T 300 propane

Temperatures in K, pressures in bar.
"""
import argparse

import numpy as np

from . import PengRobinson, SRK, pt_flash, bubble_t, dew_t


def _parse_feed(items):
    names, z = [], []
    for item in items:
        name, _, frac = item.partition("=")
        names.append(name)
        z.append(float(frac) if frac else 1.0)
    z = np.array(z)
    return names, z / z.sum()


def main(argv=None):
    p = argparse.ArgumentParser(prog="cubiceos", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["flash", "bubble", "dew", "psat"])
    p.add_argument("feed", nargs="+", help="component=molefraction ...")
    p.add_argument("-T", type=float, help="temperature [K]")
    p.add_argument("-P", type=float, help="pressure [bar]")
    p.add_argument("--eos", choices=["pr", "srk"], default="pr")
    a = p.parse_args(argv)
    names, z = _parse_feed(a.feed)
    eos = (PengRobinson if a.eos == "pr" else SRK)(names)

    if a.mode == "psat":
        for i, n in enumerate(names):
            print(f"{n}: Psat({a.T} K) = {eos.psat(a.T, i) / 1e5:.4f} bar")
    elif a.mode == "flash":
        r = pt_flash(eos, a.T, a.P * 1e5, z)
        print(f"{eos.name} flash at {a.T} K, {a.P} bar: {r.phases} phase(s), vapor fraction {r.beta:.5f}")
        print(f"{'component':12s} {'z':>8s} {'x (liq)':>9s} {'y (vap)':>9s} {'K':>9s}")
        for i, n in enumerate(names):
            print(f"{n:12s} {z[i]:8.4f} {r.x[i]:9.4f} {r.y[i]:9.4f} {r.K[i]:9.4f}")
    else:
        fn = bubble_t if a.mode == "bubble" else dew_t
        T = fn(eos, a.P * 1e5, z)
        print(f"{a.mode} point at {a.P} bar: T = {T:.2f} K ({T - 273.15:.2f} C)")


if __name__ == "__main__":
    main()
