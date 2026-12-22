"""Project a source-frame waveform through the LISA response onto A/E/T.

The signal model is the stationary-phase composition

    s_c(f) = F_c^+(t(f), f) h_+(f) + F_c^x(t(f), f) h_x(f),      c in {A, E, T}

where F_c^{+,x} are the full frequency-dependent TDI transfer functions built
from gw_response's single-link response and 1.5-generation TDI matrices,
evaluated at the constellation configuration at t(f) (leading-order Newtonian
chirp relation t(f) = tc - K Mc^{-5/3} f^{-8/3}), and the polarization angle
rotates (h+, hx) before projection (Cutler 1998 convention).

CONVENTION BRIDGES to gw_response (each established against the real LDC1-1
data -- validations 05/06 -- and documented in NOTES.md):

1. POLARIZATION_NORM = sqrt(2): gw_response's polarization_tensors_PC returns
   e/sqrt(2) (GWB unit-tensor-norm convention); the GW-signal convention the
   LDC data and ripple follow is e+ = uu - vv.
2. Wavevector = MINUS the sky-position unit vector: gw_response feeds the sky
   direction n_sky straight in as the propagation vector; the wave physically
   propagates along -n_sky. Getting this wrong is invisible to per-channel
   match statistics (absorbed by time/phase maximization) but produces an
   inter-channel A/E phase error ~ 2pi/3 + x(f) that would corrupt any
   common-phase likelihood. With the flip, the LDC-manual eqs (16)-(17)
   iota/psi convert with NO extra remaps, and the joint A+E match against the
   LDC1-1 noiseless data is 1.00000.

The polarization basis (u, v and the tensors) is still built from the true
sky point, which is why this module calls gw_response's functional API rather
than the Response class (whose methods derive the wavevector internally).

Two evaluation modes:
  - signal(...): FIXED grid -- frequencies past the merger cutoff are zeroed
    multiplicatively, output shape always (len(fs), 3), f_ref = fs[-1] for
    every params value. Use for anything evaluated at many parameter points.
  - signal_masked(...): grid sliced at the merger cutoff (params-dependent
    length); single-evaluation-point use only (e.g. Fisher derivatives).

vmap over (t_i, f_i) is load-bearing: a Python loop unrolls into the traced
graph and explodes XLA compile time/memory.

Parameter vector (see params.py):
    [log10(Mc), eta, log10(dL), cos(iota), phic, tc, lambda, beta, chi1, chi2, psi]
with lambda/beta the SSB ecliptic longitude/latitude and tc in seconds from
the observation epoch (t = 0, also the orbit epoch).
"""

import gw_response as gwr
import jax
import jax.numpy as jnp
from gw_response.single_link import (get_single_link_response,
                                     polarization_tensors_PC, unit_vec,
                                     uv_analytical)
from gw_response.tdi import TDI_map, build_tdi

from .constants import BUFFER_SEC, MSUN, YEAR
from .utils import m1_m2_from_mchirp_eta, t_of_frequency
from .waveforms import waveform_d, waveform_xhm

POLARIZATION_NORM = 2.0**0.5


def build_lisa(**kwargs):
    """The LISA constellation (rigid analytic orbits by default)."""
    return gwr.LISA(**kwargs)


def _waveform_pols(params, fs, approximant):
    """(h+, hx) on `fs` with psi rotation applied; also returns the merger keep-mask."""
    logmc, eta, logdl, cosiota, phic, tc, lam, beta, chi1, chi2, psi = params
    mc = 10**logmc
    dl = 10**logdl
    iota = jnp.arccos(cosiota)

    t_vec = t_of_frequency(mc * MSUN, tc, fs)
    keep = (t_vec <= tc - BUFFER_SEC).astype(fs.dtype)

    if approximant == "XHM":
        m1, m2 = m1_m2_from_mchirp_eta(mc, eta)
        theta_wf = jnp.array([m1, m2, chi1, chi2, dl, tc, phic, iota])
        hp, hc = waveform_xhm(theta_wf, fs)
    elif approximant == "D":
        theta_wf = jnp.array([mc, eta, chi1, chi2, dl, tc, phic, iota])
        hp, hc = waveform_d(theta_wf, fs)
    else:
        raise ValueError(f"Unknown approximant: {approximant}")

    cos2psi, sin2psi = jnp.cos(2 * psi), jnp.sin(2 * psi)
    hp, hc = hp * cos2psi - hc * sin2psi, hp * sin2psi + hc * cos2psi
    return hp, hc, keep, t_vec


def _project(lisa, theta_sky, phi_sky, t_in_years, fs, hp, hc,
             tdi_combination="AET"):
    """vmap the per-frequency TDI projection over paired (t_i, f_i)."""
    u, v = uv_analytical(jnp.atleast_1d(theta_sky), jnp.atleast_1d(phi_sky))
    p_plus, p_cross = polarization_tensors_PC(u, v)
    # propagation direction, NOT the sky direction (convention bridge #2)
    kvec = -unit_vec(jnp.atleast_1d(theta_sky), jnp.atleast_1d(phi_sky))
    tdi_idx = TDI_map[tdi_combination]

    def _one(t_i, f_i, hp_i, hc_i):
        arms = lisa.detector_arms(time_in_years=jnp.atleast_1d(t_i)) / lisa.armlength
        pos = lisa.satellite_positions(time_in_years=jnp.atleast_1d(t_i)) / lisa.armlength
        x = lisa.x(jnp.atleast_1d(f_i))
        y_plus = get_single_link_response(p_plus, arms, kvec, x, pos)[0, 0, :, 0]
        y_cross = get_single_link_response(p_cross, arms, kvec, x, pos)[0, 0, :, 0]
        y = y_plus * hp_i + y_cross * hc_i
        return build_tdi(tdi_idx, y[None, None, :, None], arms, x)[0, 0, :, 0]

    return POLARIZATION_NORM * jax.vmap(_one)(t_in_years, fs, hp, hc)


def signal(params, fs, lisa, approximant="D"):
    """AET signal on the FIXED grid `fs`: shape (len(fs), 3) complex, zeroed
    beyond the merger cutoff. f_ref = fs[-1] independent of params, so phic
    means the same thing at every parameter point."""
    lam = params[6]
    beta = params[7]
    theta_sky = jnp.pi / 2 - beta
    hp, hc, keep, t_vec = _waveform_pols(params, fs, approximant)
    hp = hp * keep
    hc = hc * keep
    return _project(lisa, theta_sky, lam, t_vec / YEAR, fs, hp, hc)


def signal_masked(params, fs, lisa, approximant="D"):
    """AET signal with the grid sliced at this params' merger cutoff. Returns
    (signal (N_kept, 3), f_kept). Boolean masking makes the output length
    params-dependent -- single-evaluation-point use only."""
    lam = params[6]
    beta = params[7]
    theta_sky = jnp.pi / 2 - beta
    logmc, tc = params[0], params[5]
    t_vec = t_of_frequency(10**logmc * MSUN, tc, fs)
    mask = t_vec <= tc - BUFFER_SEC
    f_kept = fs[mask]

    hp, hc, _, t_kept = _waveform_pols(params, f_kept, approximant)
    return _project(lisa, theta_sky, lam, t_kept / YEAR, f_kept, hp, hc), f_kept
