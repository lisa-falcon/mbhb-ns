"""Collaborator-SBI events (falcon / dsbi-ldc-mbhb, sim_jax fixed-window pipeline): load the processed,
whitened TD observation x_obs (2, 8640) and invert its known linear chain back to our frequency-domain
data convention.

Their chain (performance_run/sim_jax.py::_BatchedPipeline.process_one, flow-matching branch, 2026-11-17):
    x = irfft( embed_band( dt * rfft(win * td)[band] * whiten ) ) * n / (2 sqrt(M)),
    whiten = sqrt(4 df / S)  (mbhb_sbi.data.make_grid: our diagonal PSD on the standard LDC1-1 band),
    FFT origin = the standard merger-window start t_start (_window_t_start below).
So d_fd = rfft(x)[band] * 2 sqrt(M) / n / whiten is exactly `dt * rfft(win * td)[band]`: our data
convention with t0 = t_start. Parameter bridge (sim_jax.z_to_theta11): cos_iota -> -cos_iota, psi -> -psi,
phic = phi0 + 0.758773, tc = 24960000 + t_c_yrs * 365.25 d, beta = arcsin(sin_beta).
"""

import jax.numpy as jnp
import numpy as np

from mbhb_ns import noise as noise_mod
from mbhb_ns.params import PARAM_NAMES_11 as N11

TC_ABS = 24960000.0
YEAR_J = 365.25 * 86400.0
PHASE_ANCHOR = 0.758773


def z_to_theta11(z):
    z = np.atleast_2d(np.asarray(z, float)); out = np.empty_like(z); c = {n: i for i, n in enumerate(N11)}
    out[:, c["log10_Mc"]] = z[:, 0]; out[:, c["eta"]] = z[:, 1]; out[:, c["log10_dL"]] = z[:, 2]
    out[:, c["cos_iota"]] = -z[:, 3]; out[:, c["phic"]] = np.mod(z[:, 4] + PHASE_ANCHOR, 2 * np.pi)
    out[:, c["tc"]] = TC_ABS + z[:, 5] * YEAR_J; out[:, c["lambda"]] = z[:, 6]
    out[:, c["beta"]] = np.arcsin(np.clip(z[:, 7], -1, 1)); out[:, c["psi"]] = -z[:, 8]
    out[:, c["chi1"]] = z[:, 9]; out[:, c["chi2"]] = z[:, 10]
    return out


REPO = "lisa-falcon/mbhb-posteriors"                                   # public HF dataset: <event>/event.npz holds x_obs and the truth
_T_START_CACHE = {}


def _window_t_start(grid) -> float:
    """t_s of the standard merger window (cached; from the same code path simulate_td/load_merger_window use)."""
    key = (grid.n_td, grid.dt)
    if key not in _T_START_CACHE:
        from mbhb_ns.params import injection_array
        from mbhb_ns.simulate import simulate_td
        w = simulate_td(np.asarray(injection_array()), key=None, duration=grid.n_td * grid.dt, dt=grid.dt, fixed_shape=True)
        _T_START_CACHE[key] = float(np.asarray(w["t_s"])[0])
    return _T_START_CACHE[key]


def frame():
    """The fixed analysis frame shared by every event: band frequencies, df, diagonal PSD (A, E), FFT origin t0."""
    from mbhb_sbi import data as sbdata
    grid = sbdata.make_grid(); fs = np.asarray(grid.fs_band)
    psd = np.asarray(noise_mod.noise_psd_diagonal(jnp.asarray(fs)))[:, :2]
    return dict(grid=grid, fs=fs, df=float(grid.df), psd=psd, t0=float(_window_t_start(grid)),
                band_idx=np.flatnonzero(np.asarray(grid.band_mask)), whiten=np.asarray(grid.whiten), n=grid.n_td, M=len(fs))


def load(event, repo=REPO):
    """Download <event>/event.npz from the dataset and invert the whitening chain to our FD data convention.
    The six redrawn injections were run under the label injection_0XX_r6 (which fixes their RNG keys); the suffix is dropped here.
    The dataset's truth omits the coalescence phase, so truth[phic] is set to the anchor (the likelihoods are phase-marginalised)."""
    from huggingface_hub import hf_hub_download
    F = frame(); n, M = F["n"], F["M"]
    z = np.load(hf_hub_download(repo, f"{event.removesuffix('_r6')}/event.npz", repo_type="dataset"))
    x = np.asarray(z["x_obs"], np.float64)                     # (2, n)
    assert x.shape == (2, n)
    d_fd = np.fft.rfft(x.T, axis=0)[F["band_idx"]] * (2.0 * np.sqrt(M) / n) / F["whiten"]
    t = np.asarray(z["truth"], float).reshape(-1, 10)            # per source: log10_Mc eta log10_DL cos_iota t_c_yrs lambda sin_beta a1 a2 psi
    zf = np.zeros((len(t), 11)); zf[:, [0, 1, 2, 3, 5, 6, 7, 9, 10, 8]] = t
    truth = z_to_theta11(zf)
    return dict(fs=F["fs"], df=F["df"], psd=F["psd"], d=d_fd, t0=F["t0"], truth=truth[0] if len(truth) == 1 else truth,
                n=n, M=M, band_idx=F["band_idx"], x_obs=x, whiten=F["whiten"])
