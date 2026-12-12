"""Generalized compressibility chart (Z vs reduced pressure) from Peng-Robinson.

This reproduces the shape of the Standing-Katz / Nelson-Obert charts from
nothing but the EOS and methane's critical constants.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cubiceos import PengRobinson  # noqa: E402

eos = PengRobinson("methane")
Tc, Pc = eos.Tc[0], eos.Pc[0]
Pr = np.linspace(0.05, 10, 300)
fig, ax = plt.subplots(figsize=(7, 5))
cmap = plt.get_cmap("viridis")
Trs = [1.05, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0]
for k, Tr in enumerate(Trs):
    Z = [eos.Z(Tr * Tc, p * Pc, [1.0]) for p in Pr]
    ax.plot(Pr, Z, color=cmap(k / (len(Trs) - 1)), label=f"Tr = {Tr}")
ax.set_xlabel("Reduced pressure  P / Pc")
ax.set_ylabel("Compressibility factor  Z")
ax.set_title("Generalized Z chart from the Peng-Robinson EOS")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, ncol=3)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "docs", "z_chart.png")
fig.savefig(out, dpi=150)
print("saved", os.path.normpath(out))
