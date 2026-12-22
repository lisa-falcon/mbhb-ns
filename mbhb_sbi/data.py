"""The fixed data grid of the collaborator's simulations: a one-day window at dt = 10 s, a Tukey taper, the standard
LDC1-1 analysis band and the whitening sqrt(4 df / S) for A and E."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.signal.windows import tukey

from mbhb_ns import noise as noise_mod
from mbhb_ns.params import injection_array

TUKEY_ALPHA = 0.2


class DataGrid(NamedTuple):
    fs_band: jnp.ndarray     # (N_band,) analysis frequencies
    df: float
    whiten: np.ndarray       # (N_band, 2) sqrt(4 df / S) for A, E
    n_td: int                # window length in samples
    dt: float
    band_mask: np.ndarray    # mask into the window's rfft grid
    win: np.ndarray          # the taper (part of the processing chain)


def make_grid(duration=86400.0, dt=10.0):
    from mbhb_ns.utils import standard_analysis_band

    truth = np.asarray(injection_array())
    n = int(round(duration / dt))
    _, band, fs_np, df = standard_analysis_band(truth, duration, dt)
    fs_band = jnp.asarray(fs_np)
    psd = np.asarray(noise_mod.noise_psd_diagonal(fs_band))[:, :2]
    whiten = np.sqrt(4.0 * df / psd)
    return DataGrid(fs_band=fs_band, df=df, whiten=whiten, n_td=n, dt=dt,
                    band_mask=band, win=tukey(n, TUKEY_ALPHA))
