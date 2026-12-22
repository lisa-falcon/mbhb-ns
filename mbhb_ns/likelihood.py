"""A+E Whittle likelihood on a fixed frequency grid.

The likelihood is the standard frequency-domain Gaussian (Whittle) form over
the science channels (A, E by default -- the analytic T PSD is not
trustworthy at low frequency, NOTES section 7):

    log L(theta) = (d|h(theta)) - (h(theta)|h(theta))/2 [- (d|d)/2]

with the one-sided noise-weighted inner product, per channel c:

    (a|b) = 4 df sum_f Re[a_c(f)* b_c(f)] / S_c(f)

Conventions (all validated against the real LDC1-1 data, NOTES section 8):
the signal model lives in the ABSOLUTE time convention; data produced by
windowing a time series is in the window-start convention, so pass the
window start time as `t0` and the model is translated by e^{2 pi i f t0}.
Frequency-domain injections from simulate_fd need t0 = 0 (default).

The returned closure is pure JAX: jit and vmap freely. Fixed grid, fixed
data: every parameter evaluation reuses one compiled program.
"""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import response as resp
from .constants import BUFFER_SEC, MSUN, YEAR
from .utils import t_of_frequency

CHANNELS_AE = (0, 1)


def inner_product(a, b, psd, df):
    """4 df sum Re[a* b] / S, summed over frequencies and channels.

    a, b: (N, C) complex; psd: (N, C) real one-sided PSDs.
    """
    return 4.0 * df * jnp.sum(jnp.real(jnp.conj(a) * b) / psd)


def make_likelihood(data, fs, df, psd, lisa, approximant="D",
                    channels=CHANNELS_AE, t0=0.0, include_data_norm=True):
    """Build logL(params) for fixed data on a fixed grid.

    data: (N, >=len(channels)) complex frequency-domain data (window-start
          convention if it came from an FFT of a window starting at t0)
    fs:   (N,) frequency grid, df: spacing
    psd:  (N, >=len(channels)) real one-sided PSDs (same channel order)
    t0:   window start time of the data's FFT convention (0 for simulate_fd)

    include_data_norm subtracts (d|d)/2, so logL(truth) = 0 for a zero-noise
    injection; without it, logL(truth) = SNR^2/2.
    """
    ch = jnp.asarray(channels)
    fs = jnp.asarray(fs)
    d = jnp.asarray(data)[:, ch]
    s_psd = jnp.asarray(psd)[:, ch]
    origin = jnp.exp(2j * jnp.pi * fs * t0)[:, None]
    dd = inner_product(d, d, s_psd, df)

    def loglike(params):
        s = resp.signal(params, fs, lisa, approximant=approximant)[:, ch] * origin
        dh = inner_product(d, s, s_psd, df)
        hh = inner_product(s, s, s_psd, df)
        out = dh - 0.5 * hh
        return out - 0.5 * dd if include_data_norm else out

    return loglike


def optimal_snr(params, fs, df, psd, lisa, approximant="D",
                channels=CHANNELS_AE):
    """sqrt((h|h)) of the model at `params` over the selected channels."""
    ch = jnp.asarray(channels)
    s = resp.signal(jnp.asarray(params), jnp.asarray(fs), lisa,
                    approximant=approximant)[:, ch]
    return jnp.sqrt(inner_product(s, s, jnp.asarray(psd)[:, ch], df))


# ---------------------------------------------------------------------------
# fast/slow cached likelihood (modular-jim cache protocol, LISA version)
# ---------------------------------------------------------------------------

class FastSlowLikelihood(NamedTuple):
    """The modular-jim cache protocol adapted to LISA.

    generate_cache(params) -> cache   (the SLOW stage: waveform kernel +
                                       TDI transfer functions)
    eval_fast(params, cache) -> logL  (algebra only, no waveform/response)
    loglike(params) -> logL           (= eval_fast(params, generate_cache(params)):
                                       exact by construction, equals
                                       make_likelihood's value)

    The cache is an opaque dict (the sampler never inspects it):
      'h22'     -- (2,2) waveform kernel: (Mc, eta, chi1, chi2, tc) baked in,
                   (dL, iota, phic, psi) stripped
      't_plus', 't_cross' -- TDI transfer arrays (channels selected), from
                   (Mc, tc) via the t(f) map and the sky position (lam, beta)
      'tc_ref'  -- the tc the cache was built at

    Fast-parameter semantics:
      EXACT : log10_dL, cos_iota, phic, psi  (pure algebra on the cache)
      RAMP  : tc -- the waveform's tc-dependence is an exact linear phase
              ramp (tests pin this), but the transfer functions stay frozen
              at t(f; tc_ref). The constellation moves on ~day timescales,
              so the error is negligible for |dtc| << hours (quantified in
              validation 16).
      SLOW  : Mc, eta, chi1, chi2 (waveform + t(f)), lam, beta (transfers)
    """
    generate_cache: Callable
    eval_fast: Callable
    loglike: Callable


def log_i0(x):
    """Numerically stable log of the modified Bessel function I0 (modular-jim
    pattern): log I0(x) = log(i0e(x)) + x."""
    return jnp.log(jax.scipy.special.i0e(x)) + x


def make_fastslow_likelihood(data, fs, df, psd, lisa, approximant="D",
                             channels=CHANNELS_AE, t0=0.0,
                             include_data_norm=True,
                             phase_marginalized=False,
                             time_marginalized=False,
                             tc_range=(-500.0, 500.0), tc_step=0.05):
    """Build the cached fast/slow likelihood (same data conventions as
    make_likelihood; the standard form must agree with it to numerical
    precision).

    Marginalizations (dispatch inside the fast path, cache unchanged --
    modular-jim protocol):
      phase_marginalized: analytic phic marginalization for the (2,2) signal,
        logL = log I0(|kappa|) - (h|h)/2 [- (d|d)/2] with kappa the complex
        matched filter. phic in `params` is ignored.
      time_marginalized: uniform marginalization of the coalescence-time
        shift over `tc_range` (seconds; the window center is the tc the
        cache was built at). LISA adaptation of the modular-jim scheme: their
        FFT time grid is the band's own Nyquist grid (~ms steps for LVK) but
        would be ~74 s steps for our narrow band, so instead the matched
        filter is evaluated by a direct transform on a fine grid covering
        ONLY the window (step `tc_step`; a peak of width sigma_tc sampled at
        step ~ sigma is exponentially accurate, and sigma_tc ~ 0.1 s here).
        This also lifts the regular-grid requirement.
      Both together: logsumexp over time of log I0 (modular-jim
        _compute_phase_time_marginalized pattern).
    """
    ch = jnp.asarray(channels)
    fs = jnp.asarray(fs)
    d = jnp.asarray(data)[:, ch]
    s_psd = jnp.asarray(psd)[:, ch]
    origin = jnp.exp(2j * jnp.pi * fs * t0)[:, None]
    dd = inner_product(d, d, s_psd, df)
    ones = jnp.ones_like(fs) + 0j
    zeros = jnp.zeros_like(fs) + 0j

    if time_marginalized:
        dts = jnp.asarray(np.arange(tc_range[0], tc_range[1] + 0.5 * tc_step,
                                    tc_step))
        n_tc = len(dts)
        # precomputed phase matrix (static grids): per-eval cost is one
        # matmul instead of ~2e7 complex exponentials
        e_scan = jnp.exp(2j * jnp.pi * dts[:, None] * fs[None, :])

    def generate_cache(params):
        # waveform kernel: strip dL (-> 1 Mpc), iota (-> 0), phic (-> 0),
        # psi (-> 0); h22 = hp under those settings
        p_kernel = jnp.asarray(params)
        p_kernel = p_kernel.at[2].set(0.0).at[3].set(1.0)
        p_kernel = p_kernel.at[4].set(0.0).at[10].set(0.0)
        h22 = resp._waveform_pols(p_kernel, fs, approximant)[0]

        lam, beta, tc = params[6], params[7], params[5]
        theta_sky = jnp.pi / 2 - beta
        t_vec = t_of_frequency(10 ** params[0] * MSUN, tc, fs)
        keep = (t_vec <= tc - BUFFER_SEC).astype(fs.dtype)
        t_yr = t_vec / YEAR
        t_plus = resp._project(lisa, theta_sky, lam, t_yr, fs, ones, zeros)[:, ch]
        t_cross = resp._project(lisa, theta_sky, lam, t_yr, fs, zeros, ones)[:, ch]
        return dict(h22=h22 * keep, t_plus=t_plus, t_cross=t_cross,
                    tc_ref=tc)

    def _assemble(params, cache, with_phic, with_dtc):
        """Signal from the cache; phic/dtc optionally zeroed (marginalized)."""
        logdl, cosi, psi = params[2], params[3], params[10]
        phic = params[4] if with_phic else 0.0
        dtc = (params[5] - cache["tc_ref"]) if with_dtc else 0.0
        # (2,2) polarization factors; phic sign fixed by the consistency test
        # against make_likelihood
        a_plus = 0.5 * (1.0 + cosi**2)
        a_cross = -1j * cosi
        c2, s2 = jnp.cos(2 * psi), jnp.sin(2 * psi)
        scale = 10.0 ** (-logdl) * jnp.exp(2j * phic) \
            * jnp.exp(-2j * jnp.pi * fs * dtc)
        hp = cache["h22"] * scale * (a_plus * c2 - a_cross * s2)
        hc = cache["h22"] * scale * (a_plus * s2 + a_cross * c2)
        return (cache["t_plus"] * hp[:, None]
                + cache["t_cross"] * hc[:, None]) * origin

    def _kappa_per_freq(s):
        """Per-frequency complex matched filter, channel-summed:
        4 df conj(s) d / S (modular-jim's complex_d_inner_h_per_freq)."""
        return 4.0 * df * jnp.sum(jnp.conj(s) * d / s_psd, axis=1)

    def _time_scan(g):
        """Complex matched filter at every window time shift:
        z(dtc_j) = sum_k g_k e^{+2 pi i f_k dtc_j} (precomputed-matrix
        transform over the window grid only)."""
        return e_scan @ g

    def eval_fast(params, cache):
        norm = 0.5 * dd if include_data_norm else 0.0
        if not phase_marginalized and not time_marginalized:
            s = _assemble(params, cache, with_phic=True, with_dtc=True)
            dh = inner_product(d, s, s_psd, df)
            hh = inner_product(s, s, s_psd, df)
            return dh - 0.5 * hh - norm

        if phase_marginalized and not time_marginalized:
            s = _assemble(params, cache, with_phic=False, with_dtc=True)
            kappa = jnp.sum(_kappa_per_freq(s))
            hh = inner_product(s, s, s_psd, df)
            return log_i0(jnp.abs(kappa)) - 0.5 * hh - norm

        # time marginalization paths: dtc scanned by FFT, tc param is the
        # window center (the cache's tc_ref)
        s = _assemble(params, cache, with_phic=not phase_marginalized,
                      with_dtc=False)
        z = _time_scan(_kappa_per_freq(s))
        hh = inner_product(s, s, s_psd, df)
        if phase_marginalized:
            per_t = log_i0(jnp.abs(z))
        else:
            per_t = jnp.real(z)
        return (jax.scipy.special.logsumexp(per_t) - jnp.log(n_tc)
                - 0.5 * hh - norm)

    def loglike(params):
        params = jnp.asarray(params)
        return eval_fast(params, generate_cache(params))

    return FastSlowLikelihood(generate_cache, eval_fast, loglike)
