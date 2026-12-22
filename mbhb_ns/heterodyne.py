"""Heterodyned (relative-binning) likelihood on a KNOWN reference waveform.

Port of modular-jim's HeterodynedMatchedFilterLikelihood (Zackay, Dai &
Venumadhav 2018, arXiv:1806.08792; jim conventions) to the LISA A/E setting,
for VALIDATION use: the reference is the known injection, so there is no
reference-search step. Precomputes per-bin summary data at full frequency
resolution against the reference signal, then evaluates logL at arbitrary
parameters from the waveform ratio r = h/h_ref at sparse bin centers and
lower edges only (2 n_bins signal evaluations instead of the full grid).

Same data conventions and marginalization semantics as
likelihood.make_fastslow_likelihood -- including the (d|d)/2 subtraction and
the uniform tc-grid normalization -- so heterodyned and exact logL (and
hence logZ) are directly comparable. The window-origin ramp e^{2 pi i f t0}
is folded into the full-resolution reference used for the summaries; it
cancels in the sparse ratios.

Time marginalization uses the reference's E-matrix trick: the tc-shift ramp
is linear-interpolated per bin, so the whole tc grid costs one
(n_tc, n_bins) matmul pair instead of a dense scan over the full grid.

Accuracy is a controlled approximation in n_bins: validated in
validation/28 against the exact likelihood over the full 9-D posterior.
"""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import response as resp
from .likelihood import CHANNELS_AE, log_i0


def phase_binning(fs, n_bins, chi=1.0):
    """Bin edges/centers with equal maximum chirp-phase change per bin
    (jim's implementation of Eq. (7) of arXiv:2302.05333); concentrates
    bins at low frequency where the phase evolves fastest."""
    from scipy.interpolate import interp1d

    fs = np.asarray(fs)
    f_low, f_high = fs[0], fs[-1]
    gamma = np.arange(-5, 6) / 3.0
    f_star = np.where(gamma >= 0, f_high, f_low)
    phase = 2 * np.pi * chi * np.sum(
        (fs[:, None] / f_star) ** gamma * np.sign(gamma), axis=1)
    targets = np.linspace(phase[0], phase[-1], n_bins + 1)
    edges = interp1d(phase, fs)(targets)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


class HeterodynedLikelihood(NamedTuple):
    loglike: Callable
    f_centers: np.ndarray
    f_low: np.ndarray
    n_bins: int


def make_heterodyned_likelihood(data, fs, df, psd, lisa, ref_params,
                                approximant="D", channels=CHANNELS_AE,
                                t0=0.0, include_data_norm=True,
                                phase_marginalized=False,
                                time_marginalized=False,
                                tc_range=(-50.0, 50.0), tc_step=0.1,
                                n_bins=128, h_ref_full=None):
    """Build the relative-binning logL(params) about a known reference.

    Arguments mirror likelihood.make_fastslow_likelihood plus:
      ref_params: 11-parameter reference vector (the injection truth for
                  validation use); summaries and ratios are taken about
                  resp.signal(ref_params).
      n_bins:     number of phase-spaced frequency bins.
      h_ref_full: optional precomputed reference signal on the FULL grid,
                  shape (len(fs), n_channels-as-selected), WITHOUT the
                  origin ramp (it is applied here). For very long
                  frequency grids where a single resp.signal vmap would
                  exhaust device memory -- generate in chunks and pass in.
    """
    ch = np.asarray(channels)
    fs = np.asarray(fs)
    d = np.asarray(data)[:, ch]
    s_psd = np.asarray(psd)[:, ch]
    origin = np.exp(2j * np.pi * fs * t0)[:, None]
    dd = 4.0 * df * np.sum(np.abs(d) ** 2 / s_psd)

    # ---- one-time setup at full resolution (numpy) ----
    edges, centers = phase_binning(fs, n_bins)
    idx = np.clip(np.searchsorted(edges, fs, side="right") - 1, 0, n_bins - 1)
    f_off = fs - centers[idx]

    ref_params = jnp.asarray(ref_params)
    if h_ref_full is None:
        h_ref_full = np.asarray(
            resp.signal(ref_params, jnp.asarray(fs), lisa,
                        approximant=approximant))[:, ch]
    h_ref_full = np.asarray(h_ref_full) * origin

    w = 4.0 * df * d * np.conj(h_ref_full) / s_psd          # (N, C)
    p = 4.0 * df * np.abs(h_ref_full) ** 2 / s_psd          # (N, C)
    A0 = np.zeros((n_bins, len(ch)), dtype=complex)
    A1 = np.zeros_like(A0)
    B0 = np.zeros((n_bins, len(ch)))
    B1 = np.zeros_like(B0)
    np.add.at(A0, idx, w)
    np.add.at(A1, idx, w * f_off[:, None])
    np.add.at(B0, idx, p)
    np.add.at(B1, idx, p * f_off[:, None])

    f_lo_edges = edges[:-1]
    f_sparse = jnp.asarray(np.concatenate([centers, f_lo_edges]))
    h_ref_sparse = np.asarray(resp.signal(ref_params, f_sparse, lisa,
                                          approximant=approximant))[:, ch]
    h_ref_c, h_ref_l = h_ref_sparse[:n_bins], h_ref_sparse[n_bins:]
    # RELATIVE threshold, not just exact zeros: prior-wide proposals shift
    # the merger cutoff, and bins where |h_ref| is tiny produce exploding
    # ratios (seen as logZ ~ +1e8 in truncated-band NS runs). Bins below
    # 1e-4 of the reference peak carry negligible summary weight anyway.
    tiny = 1e-4 * np.abs(h_ref_sparse).max()
    live_c = np.abs(h_ref_c) > tiny
    live_l = np.abs(h_ref_l) > tiny
    safe_c = jnp.asarray(np.where(live_c, h_ref_c, 1.0))
    safe_l = jnp.asarray(np.where(live_l, h_ref_l, 1.0))
    live_c, live_l = jnp.asarray(live_c), jnp.asarray(live_l)
    inv_dfb = jnp.asarray(1.0 / (f_lo_edges - centers))     # (n_bins,)

    A0, A1 = jnp.asarray(A0), jnp.asarray(A1)
    B0, B1 = jnp.asarray(B0), jnp.asarray(B1)

    if time_marginalized:
        dts = np.arange(tc_range[0], tc_range[1] + 0.5 * tc_step, tc_step)
        n_tc = len(dts)
        e_center = jnp.asarray(
            np.exp(2j * np.pi * dts[:, None] * centers[None, :]))
        e_low = jnp.asarray(
            np.exp(2j * np.pi * dts[:, None] * f_lo_edges[None, :]))

    norm = 0.5 * dd if include_data_norm else 0.0

    def _ratios(params, with_phic):
        pp = jnp.asarray(params)
        if phase_marginalized or not with_phic:
            pp = pp.at[4].set(0.0)
        h = resp.signal(pp, f_sparse, lisa, approximant=approximant)[:, ch]
        r0 = jnp.where(live_c, h[:n_bins] / safe_c, 0.0)
        rl = jnp.where(live_l, h[n_bins:] / safe_l, 0.0)
        # clip runaway ratios (proposal power where the reference has ~none)
        r0 = jnp.where(jnp.abs(r0) < 1e3, r0, 0.0)
        rl = jnp.where(jnp.abs(rl) < 1e3, rl, 0.0)
        r1 = (rl - r0) * inv_dfb[:, None]
        return r0, rl, r1

    def loglike(params):
        params = jnp.asarray(params)
        r0, rl, r1 = _ratios(params, with_phic=True)
        hh = jnp.sum(jnp.abs(r0) ** 2 * B0
                     + 2.0 * jnp.real(r0 * jnp.conj(r1)) * B1)

        if not time_marginalized:
            kappa = jnp.sum(A0 * jnp.conj(r0) + A1 * jnp.conj(r1))
            if phase_marginalized:
                return log_i0(jnp.abs(kappa)) - 0.5 * hh - norm
            return jnp.real(kappa) - 0.5 * hh - norm

        # E-matrix tc scan: per-bin ramp coefficients, channel-summed
        a = jnp.sum(jnp.conj(r0) * (A0 - A1 * inv_dfb[:, None]), axis=1)
        b = jnp.sum(jnp.conj(rl) * (A1 * inv_dfb[:, None]), axis=1)
        z = e_center @ a + e_low @ b
        per_t = log_i0(jnp.abs(z)) if phase_marginalized else jnp.real(z)
        return (jax.scipy.special.logsumexp(per_t) - jnp.log(n_tc)
                - 0.5 * hh - norm)

    return HeterodynedLikelihood(loglike=loglike, f_centers=centers,
                                 f_low=f_lo_edges, n_bins=n_bins)
