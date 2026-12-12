"""Phase envelope of a lean natural gas, with a few flashes inside it.

Run:  python examples/natural_gas_envelope.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cubiceos import PengRobinson, SRK, phase_envelope, pt_flash  # noqa: E402

names = ["methane", "ethane", "propane", "n-butane", "n-pentane", "co2", "nitrogen"]
z = [0.80, 0.07, 0.04, 0.03, 0.02, 0.03, 0.01]

fig, ax = plt.subplots(figsize=(7.5, 5))
for cls, color in ((PengRobinson, "#1f5aa6"), (SRK, "#c2571a")):
    eos = cls(names)
    env = phase_envelope(eos, z, P_start=1e5)
    ax.plot(env["bubble"][:, 0] - 273.15, env["bubble"][:, 1] / 1e5, "-", color=color,
            label=f"{eos.name}: bubble curve")
    ax.plot(env["dew"][:, 0] - 273.15, env["dew"][:, 1] / 1e5, "--", color=color,
            label=f"{eos.name}: dew curve")
    Tc, Pc = env["critical"]
    ax.plot(Tc - 273.15, Pc / 1e5, "o", color=color, ms=7)
    i_bar, i_therm = np.argmax(env["P"]), np.argmax(env["T"])
    print(f"{eos.name:14s} critical point {Tc - 273.15:7.1f} C {Pc / 1e5:6.1f} bar | "
          f"cricondenbar {env['P'][i_bar] / 1e5:6.1f} bar | "
          f"cricondentherm {env['T'][i_therm] - 273.15:6.1f} C")

# Liquid dropout (vapor fraction) on a grid inside the PR envelope
eos = PengRobinson(names)
for T, P in [(-60, 40), (-40, 60), (-20, 80), (0, 60)]:
    r = pt_flash(eos, T + 273.15, P * 1e5, z)
    ax.annotate(f"V = {r.beta:.2f}", (T, P), xytext=(5, 5), textcoords="offset points", fontsize=8, color="#333")
    ax.plot(T, P, "k.", ms=4)

ax.set_xlabel("Temperature [°C]")
ax.set_ylabel("Pressure [bar]")
ax.set_title("Lean natural gas: phase envelope (Michelsen continuation)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "docs", "phase_envelope.png")
fig.savefig(out, dpi=150)
print("saved", os.path.normpath(out))
