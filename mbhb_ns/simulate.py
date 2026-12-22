"""End-to-end LDC-like data simulation: signal (waveform + response) + noise.

Two products:

- simulate_fd: frequency-domain injection on an analysis grid -- the
  inference-native object (exactly what a Whittle likelihood consumes, with
  the noise drawn at the Whittle normalization E[n n^H] = C/(2 df)). Zero
  time-domain subtleties; use this for injection studies and likelihood
  tests.

- simulate_td: a merger-centered time-domain window shaped like the LDC
  extracts (same keys as the falcon Radler npz files). The signal is
  synthesized from the frequency-domain model restricted to frequencies whose
  stationary-phase time t(f) falls inside the window (content chirping
  through earlier frequencies belongs to data before the window and would
  otherwise wrap around in the inverse FFT). The model's phases are in the
  absolute-time convention (merger at the absolute tc); the window spectrum
  is obtained by the exact FFT origin translation e^{2 pi i f t0}. No fitted
  constants.
"""

import jax
import jax.numpy as jnp
import numpy as np

from . import noise as noise_mod
from . import response as resp
from .constants import MSUN
from .params import injection_array
from .utils import frequency_at_t


def simulate_fd(params, fs, df, key=None, lisa=None, approximant="D",
                tm_amp=3.0, oms_amp=15.0):
    """Frequency-domain dataset on the grid `fs` (spacing `df`).

    Returns dict with 'fs', 'df', 'signal' (N,3), 'noise' (N,3 or None),
    'data' (N,3), 'psd' (N,3,3). `key=None` gives a zero-noise injection.
    """
    lisa = lisa if lisa is not None else resp.build_lisa()
    fs = jnp.asarray(fs)
    signal = resp.signal(jnp.asarray(params), fs, lisa, approximant=approximant)
    psd = noise_mod.noise_psd_matrix(fs, lisa=lisa, tm_amp=tm_amp, oms_amp=oms_amp)
    if key is not None:
        n = noise_mod.draw_frequency_noise(key, fs, df, psd=psd)
    else:
        n = None
    data = signal + n if n is not None else signal
    return dict(fs=fs, df=df, signal=signal, noise=n, data=data, psd=psd)


def simulate_td(params, key=None, duration=86400.0, dt=10.0, lisa=None,
                approximant="D", tm_amp=3.0, oms_amp=15.0, window_pad=0.05,
                fixed_shape=False, window_center=None):
    """Merger-centered LDC-extract-like time-domain window.

    Keys mirror the LDC merger-window extracts: t_s, t_rel_s, A, E, T, dt,
    Tobs, N, tc_abs_s -- plus signal_A/E/T (noise-free) and the low-frequency
    content cutoff f_lo.

    The model's frequency-domain phases are referenced to absolute time t = 0
    (ripple places the merger at the absolute tc); the window's spectrum is
    referenced to its own start t0, so the only transformation needed is the
    exact FFT origin translation e^{2 pi i f t0}. No fitted or measured
    constants anywhere -- verified against the real LDC data (validation 08:
    no-fit real-part match 0.9999+).

    `key=None` gives a noiseless dataset.

    window_center: absolute time of the window CENTER (default: the
    params' tc, i.e. a merger-centered window). Injection campaigns
    should pass a tc-INDEPENDENT center: a window placed at the true tc
    makes the window start an exact function of tc, information a
    tc-marginalizing analysis discards -- a partial-likelihood coverage
    hazard (injection campaign, NOTES 22).
    """
    params = np.asarray(params, dtype=float)
    lisa = lisa if lisa is not None else resp.build_lisa()
    tc = params[5]
    mc_kg = 10 ** params[0] * MSUN
    n = int(round(duration / dt))
    center = tc if window_center is None else float(window_center)
    t0 = center - duration / 2.0
    freqs = np.fft.rfftfreq(n, dt)

    # content cutoff: only frequencies whose stationary time is inside the
    # window (with a pad against edge truncation); the merger cutoff is
    # applied inside the response already
    f_lo = float(frequency_at_t(mc_kg, tc, t0 + window_pad * duration))
    if fixed_shape:
        # FIXED-SHAPE path: evaluate on the full rfft grid (constant
        # length -> resp.signal compiles ONCE for any parameter draw) and
        # apply the content cutoff as a mask multiply. Numerically
        # identical to the dynamic-band path (the masked bins are exactly
        # the bins the dynamic path never fills); essential when thetas
        # span wide mass ranges (per-length recompilation otherwise).
        fs_full = jnp.asarray(freqs[1:])
        s_all = np.asarray(resp.signal(jnp.asarray(params), fs_full, lisa,
                                       approximant=approximant))
        spectrum = np.zeros((len(freqs), 3), dtype=complex)
        spectrum[1:] = s_all * (freqs[1:] >= f_lo)[:, None] \
            * np.exp(2j * np.pi * freqs[1:] * t0)[:, None]
        band = freqs >= f_lo
    else:
        band = freqs >= f_lo
        fs_band = jnp.asarray(freqs[band])
        s_fd = np.asarray(resp.signal(jnp.asarray(params), fs_band, lisa,
                                      approximant=approximant))
        # absolute time convention -> window-start convention
        spectrum = np.zeros((len(freqs), 3), dtype=complex)
        spectrum[band] = s_fd * np.exp(2j * np.pi * freqs[band] * t0)[:, None]
    signal_td = np.fft.irfft(spectrum, n=n, axis=0) / dt

    if key is not None:
        noise_td = np.asarray(noise_mod.draw_time_noise(
            key, n, dt, lisa=lisa, tm_amp=tm_amp, oms_amp=oms_amp))
        data = signal_td + noise_td
    else:
        data = signal_td

    t_s = t0 + np.arange(n) * dt
    return dict(
        t_s=t_s, t_rel_s=t_s - tc,
        A=data[:, 0], E=data[:, 1], T=data[:, 2],
        signal_A=signal_td[:, 0], signal_E=signal_td[:, 1],
        signal_T=signal_td[:, 2],
        dt=dt, Tobs=float(n * dt), N=n, tc_abs_s=float(tc),
        f_lo=f_lo, params=params,
    )


def simulate_reference(cfg, key=None, noiseless=False):
    """Time-domain dataset straight from a reference config dict (see
    mbhb_ns.config.load_reference)."""
    params = injection_array(cfg["injection"])
    sim, ds = cfg["simulator"], cfg["dataset"]
    lisa = resp.build_lisa() if sim.get("orbits", "rigid") == "rigid" else None
    if lisa is None:
        raise ValueError(f"unsupported orbits setting: {sim['orbits']}")
    return simulate_td(
        params, key=None if noiseless else key,
        duration=ds["duration"], dt=ds["dt"], lisa=lisa,
        approximant=sim["approximant"], tm_amp=sim["tm_amp"],
        oms_amp=sim["oms_amp"], window_pad=ds["window_pad"],
    )
