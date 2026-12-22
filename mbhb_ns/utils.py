"""Mass / frequency helper functions shared by the waveform and response modules.

Plain jax.numpy math (no waveform-model or LISA-response dependency), so these are
independently testable and safe to import without pulling in ripplegw or gw_response.
"""

import math

import jax.numpy as jnp
import numpy as np

from .constants import BUFFER_SEC, C_LIGHT, DF, FMIN, G_NEWTON, MSUN, T_OBS_START

_FREQ_TIME_CONST = 256 / 5 * np.pi ** (8 / 3) * (G_NEWTON * C_LIGHT**-3) ** (5 / 3)
_FREQ_TIME_CONST_INV = 1 / _FREQ_TIME_CONST


def get_total_mass(m1, m2):
    return m1 + m2


def get_eta(m1, m2):
    return (m1 * m2) / get_total_mass(m1, m2) ** 2


def get_chirp_mass(m1, m2):
    return get_total_mass(m1, m2) * get_eta(m1, m2) ** (3 / 5)


def get_mtot_from_mchirp_eta(mchirp, eta):
    return mchirp * eta ** (-3 / 5)


def m1_m2_from_mchirp_eta(mchirp, eta):
    """Return (m1, m2), with m1 >= m2, given chirp mass and symmetric mass ratio."""
    m_tot = get_mtot_from_mchirp_eta(mchirp, eta)
    delta = jnp.sqrt(1 - 4 * eta)
    m1 = 0.5 * m_tot * (1 + delta)
    m2 = 0.5 * m_tot * (1 - delta)
    return m1, m2


def frequency_at_t(chirp_mass, t_coal, t):
    """Instantaneous GW frequency at time t (leading-order Newtonian inspiral).

    `chirp_mass` in kg; times in seconds.
    """
    return (_FREQ_TIME_CONST * chirp_mass ** (5 / 3) * (t_coal - t)) ** (-3 / 8)


def t_of_frequency(chirp_mass, t_coal, f):
    """Time (same units as t_coal) at which the GW frequency equals f."""
    return t_coal - _FREQ_TIME_CONST_INV * chirp_mass ** (-5 / 3) * f ** (-8 / 3)


def default_frequency_grid(mchirp_msun, t_coal, fmin=FMIN, df=DF, buffer_sec=BUFFER_SEC,
                           t_obs_start=T_OBS_START):
    """Linear frequency grid at spacing `df` (Hz) from `fmin` (clamped so the grid
    never implies data from before `t_obs_start`) up to the system's merger cutoff
    `buffer_sec` before coalescence, via the same Newtonian `frequency_at_t` relation
    the response uses to mask signals near merger.

    Host-side numpy, built once per injection.
    """
    mc_kg = mchirp_msun * MSUN
    fmin_obs = float(frequency_at_t(mc_kg, t_coal, t_obs_start))
    fmin = max(fmin, fmin_obs)
    fmax = frequency_at_t(mc_kg, t_coal, t_coal - buffer_sec)
    n = int(math.ceil((fmax - fmin) / df)) + 1
    return np.linspace(fmin, fmin + (n - 1) * df, n)


def bandlimit(x, dt, lo, hi):
    """Brickwall bandpass of a real time series to [lo, hi] Hz.

    Used to band-limit LDC TD extracts for plotting/comparison: the LDC
    stream carries long-wavelength sub-band modulation that band-limited
    signal models (correctly) never generate. numpy only.
    """
    import numpy as np

    xf = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), dt)
    xf[(f < lo) | (f > hi)] = 0.0
    return np.fft.irfft(xf, n=len(x))


def standard_analysis_band(params, duration=86400.0, dt=10.0,
                           early=8 * 3600.0, late=3.0):
    """The project-standard analysis band for a merger-centered window.

    Returns (freqs_full, band_mask, fs_band, df): rfft grid of the window
    and the mask selecting [f(tc - early), f(tc - late)]. This block was
    previously repeated inline in every validation script.
    """
    import numpy as np

    params = np.asarray(params, dtype=float)
    mc_kg = 10 ** params[0] * 1.988409870698051e30  # MSUN
    tc = params[5]
    n = int(round(duration / dt))
    freqs = np.fft.rfftfreq(n, dt)
    band = (freqs >= float(frequency_at_t(mc_kg, tc, tc - early))) & \
           (freqs <= float(frequency_at_t(mc_kg, tc, tc - late)))
    return freqs, band, freqs[band], float(freqs[1] - freqs[0])
