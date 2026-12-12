"""cubiceos: cubic equations of state and phase equilibrium from scratch."""

from .components import COMPONENTS, Component
from .eos import R, PengRobinson, SRK
from .flash import (pt_flash, stability, bubble_p, dew_p, bubble_t, dew_t,
                    phase_envelope, rachford_rice, wilson_k)

__all__ = ["COMPONENTS", "Component", "R", "PengRobinson", "SRK", "pt_flash",
           "stability", "bubble_p", "dew_p", "bubble_t", "dew_t",
           "phase_envelope", "rachford_rice", "wilson_k"]
__version__ = "0.1.0"
