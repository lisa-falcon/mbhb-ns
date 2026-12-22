"""ripplegw waveform wrappers: IMRPhenomD / IMRPhenomXAS / IMRPhenomXHM.

All take the ripple low-level theta convention and a frequency grid `fs`, with
the phase anchored at the fixed reference frequency F_REF = 3 mHz (the LDC
convention; grid-independent, so phic means the same thing on every grid --
NOT ripple's 20 Hz default, which is meaningless for LISA):

    theta_d / theta_xas = [Mc, eta, chi1z, chi2z, dL_Mpc, tc, phic, iota]
    theta_xhm           = [m1, m2, chi1z, chi2z, dL_Mpc, tc, phic, iota]

Returns (hp, hc) complex frequency series.

LISA-specific caveats inherited from ripplegw (see NOTES.md section 5): PhenomD's
ringdown cutoff snapping assumes a uniform grid (fine for our linear grids); XAS and
D use opposite overall sign conventions for hp/hc.
"""

import jax
from ripplegw.waveforms import IMRPhenomD, IMRPhenomXAS, IMRPhenomXHM

from .constants import F_REF


@jax.jit
def waveform_xas(theta, fs):
    return IMRPhenomXAS.gen_IMRPhenomXAS_hphc(fs, theta, F_REF)


@jax.jit
def waveform_xhm(theta, fs):
    return IMRPhenomXHM.gen_IMRPhenomXHM_hphc(fs, theta, F_REF)


@jax.jit
def waveform_d(theta, fs):
    return IMRPhenomD.gen_IMRPhenomD_hphc(fs, theta, F_REF)
