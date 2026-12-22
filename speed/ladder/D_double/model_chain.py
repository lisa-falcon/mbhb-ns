"""The collaborator's processing chain (sim_jax direct model, signal_padding 1) for our two-source likelihood.

Exact chain per source (float64, used for the final importance weights):
    S(f) on the full rfft grid (our resp templates) x turn_on(f; f_lo(Mc, tc)) x e^{2 pi i f t_start}
    -> irfft / dt -> Tukey(0.2) window -> dt * rfft -> band          (= their s_k in our window FD convention)
  turn_on = 0.5 - 0.5 cos(pi u), u = clip((f / f_lo - 1) / 0.1, 0, 1), f_lo = 0PN frequency at the content start
  t_start + 0.05 T. The chain is real-linear; for these narrow-band signals it maps e^{i theta} S to
  e^{i theta} chain(S) to high accuracy (checked: chain_phase_check), so the phase marginalisation still applies.
Smooth approximation (float32-safe, relative times only; used inside NS via relative binning):
    A(f) = turn_on(f) x Tukey(t_0PN(f)) multiplying the FD template (stationary-time taper).
"""
import jax
import jax.numpy as jnp
import numpy as np
import amp_marg
import fast_response as fr
from mbhb_ns.constants import MSUN
from mbhb_ns.utils import _FREQ_TIME_CONST

G_C3 = 4.925490947641267e-06          # G Msun / c^3 [s]
TUKEY_ALPHA = 0.2


class Chain:
    def __init__(self, fs_band, band_idx, n, dt, t_start, lisa_consts, win):
        self.fs = jnp.asarray(fs_band); self.band_idx = jnp.asarray(band_idx); self.n = int(n); self.dt = float(dt)
        self.t_start = float(t_start); self.T = self.n * self.dt; self.cs = self.t_start + 0.05 * self.T
        self.f_full = jnp.asarray(np.fft.rfftfreq(self.n, self.dt)[1:]); self.lc = lisa_consts
        self.win = jnp.asarray(win)
        self.origin_full = jnp.exp(2j * jnp.pi * self.f_full * self.t_start)

    # ---------- exact chain (float64) ----------
    def f_lo_abs(self, p):
        return (_FREQ_TIME_CONST * (10.0 ** p[0] * MSUN) ** (5.0 / 3.0) * (p[5] - self.cs)) ** (-3.0 / 8.0)

    def g_chain(self, p):
        """phase-stripped template of one source through the exact chain: (M, 2) complex, window FD convention.
        p: params11 with ABSOLUTE t_c (phic ignored: the phase is applied outside)."""
        P, X = fr.templates_fast(p, self.f_full, self.lc)
        al, ga = amp_marg._alpha_gamma(p[3], p[10])
        g = 10.0 ** (-p[2]) * (al * P + ga * X)
        u = jnp.clip((self.f_full / self.f_lo_abs(p) - 1.0) / 0.1, 0.0, 1.0)
        S = g * (0.5 - 0.5 * jnp.cos(jnp.pi * u))[:, None] * self.origin_full[:, None]
        S = jnp.concatenate([jnp.zeros((1, 2), S.dtype), S], axis=0)
        td = jnp.fft.irfft(S, n=self.n, axis=0) / self.dt
        return self.dt * jnp.fft.rfft(self.win[:, None] * td, axis=0)[self.band_idx]

    # ---------- smooth factor for relative binning (float32-safe) ----------
    def afac(self, lmc, tc_rel, f, t_ref):
        """A(f) = turn_on(f) x Tukey(t_0PN(f)); tc_rel = t_c - t_ref (small). All times relative."""
        mc_s = (10.0 ** lmc) * G_C3                                       # chirp mass in seconds
        tau_cs = tc_rel + (t_ref - self.cs)                               # t_c - content start
        f_lo = (5.0 / (256.0 * tau_cs)) ** 0.375 * mc_s ** (-0.625) / jnp.pi
        u = jnp.clip((f / f_lo - 1.0) / 0.1, 0.0, 1.0)
        on = 0.5 - 0.5 * jnp.cos(jnp.pi * u)
        tau_f = (5.0 / 256.0) * mc_s ** (-5.0 / 3.0) * (jnp.pi * f) ** (-8.0 / 3.0)   # time to merger at f
        x = (tc_rel + (t_ref - self.t_start) - tau_f) / self.T          # position in the window [0, 1]
        a = TUKEY_ALPHA
        w = jnp.where(x < a / 2, 0.5 * (1 - jnp.cos(2 * jnp.pi * jnp.clip(x, 0.0, 1.0) / a)),
                      jnp.where(x > 1 - a / 2, 0.5 * (1 - jnp.cos(2 * jnp.pi * (1 - jnp.clip(x, 0.0, 1.0)) / a)), 1.0))
        return on * w


def chain_phase_check(ch, p):
    """|chain(i S) - i chain(S)| / |chain(S)|: how well the chain commutes with a complex phase."""
    P, X = fr.templates_fast(jnp.asarray(p), ch.f_full, ch.lc)
    al, ga = amp_marg._alpha_gamma(p[3], p[10]); g = 10.0 ** (-p[2]) * (al * P + ga * X)
    u = jnp.clip((ch.f_full / ch.f_lo_abs(jnp.asarray(p)) - 1.0) / 0.1, 0.0, 1.0)
    def run(S):
        S = S * (0.5 - 0.5 * jnp.cos(jnp.pi * u))[:, None] * ch.origin_full[:, None]
        S = jnp.concatenate([jnp.zeros((1, 2), S.dtype), S], axis=0)
        return ch.dt * jnp.fft.rfft(ch.win[:, None] * (jnp.fft.irfft(S, n=ch.n, axis=0) / ch.dt), axis=0)[ch.band_idx]
    a, b = run(g), run(1j * g)
    return float(jnp.linalg.norm(b - 1j * a) / jnp.linalg.norm(a))
