# cubic-eos-thermo

[![tests](https://github.com/AryaSheth100/cubic-eos-thermo/actions/workflows/tests.yml/badge.svg)](https://github.com/AryaSheth100/cubic-eos-thermo/actions/workflows/tests.yml)

Peng-Robinson and Soave-Redlich-Kwong equations of state, written from scratch in Python with NumPy/SciPy, plus the phase-equilibrium machinery that sits on top of them: fugacities, departure functions, Michelsen stability analysis, a robust two-phase PT flash, bubble/dew points, and a full **phase-envelope tracer that runs straight through the critical point**.

![Phase envelope of a lean natural gas](docs/phase_envelope.png)

```text
$ python -m cubiceos flash -T 220 -P 40 methane=0.8 ethane=0.1 propane=0.1
Peng-Robinson flash at 220.0 K, 40.0 bar: 2 phase(s), vapor fraction 0.71065
component           z   x (liq)   y (vap)         K
methane        0.8000    0.4941    0.9245    1.8711
ethane         0.1000    0.2079    0.0561    0.2697
propane        0.1000    0.2980    0.0194    0.0651
```

## Features

- **One generalized cubic** for PR and SRK: `P = RT/(v-b) - a/((v+d1 b)(v+d2 b))`
- van der Waals one-fluid mixing rules with binary interaction parameters (k_ij)
- Fugacity coefficients, Z-factor root selection by minimum Gibbs energy, density
- Residual enthalpy, entropy and Gibbs energy (departure functions)
- Pure-component vapor pressure from the equal-fugacity condition
- **Stability analysis**: Michelsen tangent-plane distance with vapor-like and liquid-like trial phases
- **PT flash**: stability test first, then successive substitution on K-values with the Rachford-Rice equation
- Bubble/dew pressure and temperature
- **Phase envelope**: Michelsen's Newton continuation with automatic switching of the specified variable
- 21-component property database (Smith, Van Ness & Abbott)
- Command-line interface: `python -m cubiceos flash | bubble | dew | psat`

## Usage

```bash
pip install numpy scipy matplotlib pytest
python -m pytest -q                              # 20 tests
python examples/natural_gas_envelope.py          # writes docs/phase_envelope.png
python examples/compressibility_chart.py         # writes docs/z_chart.png
python -m cubiceos psat -T 300 propane           # 9.986 bar (NIST: 9.98 bar)
```

```python
from cubiceos import PengRobinson, pt_flash, phase_envelope

eos = PengRobinson(["methane", "ethane", "propane", "n-butane", "n-pentane", "co2", "nitrogen"])
z = [0.80, 0.07, 0.04, 0.03, 0.02, 0.03, 0.01]

r = pt_flash(eos, T=220.0, P=40e5, z=z)       # r.beta, r.x, r.y, r.K
env = phase_envelope(eos, z)                  # env["bubble"], env["dew"], env["critical"]
eos.residual(300.0, 50e5, z)                  # Z, v, HR, SR, GR
```

## How it works

### 1. The equation of state (`eos.py`)

PR and SRK are the same equation with different constants. Writing it in the general form above with `(d1, d2) = (1+√2, 1−√2)` for PR and `(1, 0)` for SRK means every formula (the cubic in Z, ln φ, H^R, S^R) is written once and shared.

- **Pure-component parameters.** `a_i = Ω_a R²Tc²/Pc · α(T)` and `b_i = Ω_b R Tc/Pc`, where `α = [1 + m(1 − √(T/Tc))]²` and `m` is a polynomial in the acentric factor. The code also returns `dα/dT`, because it is needed for enthalpy and entropy.
- **Mixing rules.** `a = Σ Σ x_i x_j √(a_i a_j)(1 − k_ij)` and `b = Σ x_i b_i`. The k_ij table holds typical literature values for pairs with CO₂, N₂ and H₂S; hydrocarbon pairs default to 0.
- **Solving for Z.** Substituting `v = ZRT/P` gives a cubic in Z. Below the critical point there can be three real roots: the smallest is liquid-like, the largest vapor-like, the middle one is unphysical. When asked for the "stable" phase, the code picks the root with the lower residual Gibbs energy.
- **Fugacity coefficients** come from differentiating `n·G^R/RT` with respect to each mole number. The tests check this numerically: they perturb mole numbers, take finite differences of `n·G^R/RT`, and compare to the analytic `ln φ_i`.

### 2. Stability before flash (`flash.py`)

Successive substitution on K-values is the classic flash algorithm, but on its own it often collapses to the *trivial solution* (x = y = z) and reports one phase when there should be two. Michelsen's fix is to ask a different question first: *is the single-phase feed stable?*

The **tangent-plane distance** `tpd(w) = Σ w_i [ln w_i + ln φ_i(w) − ln z_i − ln φ_i(z)]` measures how much the Gibbs energy drops if a tiny amount of a trial phase with composition w forms. If any w gives tpd < 0, the feed splits. The code searches from two starting points (a vapor-like and a liquid-like trial built from Wilson K-values) and, if the feed is unstable, uses the trial composition that was found as the starting K-values for the flash.

### 3. The flash itself

With K-values in hand, the vapor fraction β solves the **Rachford-Rice** equation `Σ z_i(K_i − 1)/(1 + β(K_i − 1)) = 0`. It is monotonic between its two poles, so Brent's method on that bracket always finds the root. The flash then alternates: solve for β, compute x and y, update `K_i = φ_i^L / φ_i^V`, repeat until the K-values stop moving.

### 4. Phase envelope by continuation

Tracing an envelope by solving "bubble P at this T" point by point fails in three places: at the cricondentherm (T(P) turns around), at the cricondenbar (P(T) turns around), and at the critical point (K → 1 and the equations become singular for that kind of solver).

Michelsen's method avoids all three. The unknowns are `X = [ln K_1 … ln K_n, ln T, ln P]` and the equations are equal fugacity plus `Σ z_i(K_i − 1) = 0`, with one more equation that fixes any one variable. After each point the code:

1. computes the sensitivity `dX/dS` from the Jacobian,
2. picks whichever variable is changing fastest as the next specification (ln P on the bubble curve, an ln K near the critical point, ln T or ln P on the dew curve),
3. orients the tangent so the trace keeps moving the same way,
4. extrapolates to predict the next point and corrects it with Newton.

Near the critical point all ln K go to zero together. The tracer steps across that point symmetrically so Newton is not pulled onto the trivial solution, and the critical point is reported where the ln K values change sign. One trace covers the bubble curve, the critical point, the cricondenbar, the cricondentherm and the dew curve.

## Validation

The test suite checks the model against data and against thermodynamics itself:

| Test | What it checks |
|---|---|
| Propane vapor pressure at 300 K | PR gives 9.99 bar; NIST gives 9.98 bar |
| `Σ x_i ln φ_i = G^R/RT` | fugacity and Gibbs energy are consistent |
| `ln φ_i = ∂(nG^R/RT)/∂n_i` | analytic partial derivatives match finite differences |
| `H^R = −RT² ∂(G^R/RT)/∂T` | Gibbs-Helmholtz relation holds |
| PT flash | material balance closes; liquid and vapor fugacities are equal |
| Benzene/toluene 50/50 at 1 atm | bubble point 92 °C, inside the expected range |
| Envelope | passes through a critical point; points inside it split into two phases |

![Generalized compressibility chart from PR](docs/z_chart.png)

## Project layout

```
cubiceos/
  components.py   critical constants, acentric factors, k_ij table
  eos.py          generalized cubic, PR and SRK, fugacity, departure functions
  flash.py        Wilson K, Rachford-Rice, stability, PT flash, saturation points, envelope
  __main__.py     command-line interface
examples/         phase envelope and Z-chart scripts
tests/            pytest suite
```

## References

- D.-Y. Peng and D. B. Robinson, "A New Two-Constant Equation of State," *Ind. Eng. Chem. Fundam.* 15 (1976) 59–64.
- G. Soave, "Equilibrium constants from a modified Redlich-Kwong equation of state," *Chem. Eng. Sci.* 27 (1972) 1197–1203.
- M. L. Michelsen, "The isothermal flash problem. Part I. Stability," *Fluid Phase Equilib.* 9 (1982) 1–19.
- M. L. Michelsen, "Calculation of phase envelopes and critical points for multicomponent mixtures," *Fluid Phase Equilib.* 4 (1980) 1–10.
- J. M. Smith, H. C. Van Ness, M. M. Abbott, *Introduction to Chemical Engineering Thermodynamics*.
