"""Truth-free reference search (speed ladder rung 01b).

Port of validation/39_reference_search.py pipeline B (main repo, NOTES section 21):
prior scan of the exact phase+time-marginalised 1-day likelihood, then a vmapped,
box-preconditioned Adam from the best starts, then the conditional t_c at the optimum
(phase-marginalised likelihood scanned on the window). Validation 39 showed the
relative-binning accuracy is insensitive to reference quality at enough bins (even a
wrong-sky-mode reference passed); here the reference also seeds the chart (linear-free
time, response amplitude, rho range), which affects efficiency, not correctness.

Changes vs validation 39 [mbhb-speed]: generic data dict / box; returns an 11-vector
fiducial with t_c; timing breakdown.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from mbhb_ns import likelihood as lk
from mbhb_ns.params import PARAM_NAMES_11 as N11

NAMES9 = ["log10_Mc", "eta", "chi1", "chi2", "lambda", "beta", "log10_dL", "cos_iota", "psi"]


def search(b, box, trigger_tc, window, lisa, *, key=None, n_scan=16384, chunk=1024, n_starts=64,
           n_steps=400, lr=3e-3, tc_step=0.1):
    key = jax.random.PRNGKey(0) if key is None else key
    T = {}
    fsl = lk.make_fastslow_likelihood(b["d"], b["fs"], b["df"], b["psd"], lisa, t0=b["t0"],
                                      phase_marginalized=True, time_marginalized=True,
                                      tc_range=window, tc_step=tc_step)
    idx9 = jnp.asarray([N11.index(n) for n in NAMES9])
    base = jnp.zeros(11).at[5].set(trigger_tc)
    lo = jnp.asarray([box[n][0] for n in NAMES9]); hi = jnp.asarray([box[n][1] for n in NAMES9])
    scale = hi - lo

    def logl9(th):
        return fsl.loglike(base.at[idx9].set(th))

    batched = jax.jit(jax.vmap(logl9))
    t0 = time.perf_counter()
    k1, k2 = jax.random.split(key)
    cand = jax.random.uniform(k1, (n_scan, 9)) * scale + lo
    scores = jnp.concatenate([batched(cand[i:i + chunk]) for i in range(0, n_scan, chunk)])
    scores = jnp.where(jnp.isfinite(scores), scores, -jnp.inf)
    top = jnp.argsort(scores)[-n_starts:]
    jax.block_until_ready(top); T["scan_s"] = time.perf_counter() - t0
    grad9 = jax.grad(logl9)

    @jax.jit
    def adam_all(th0s):
        def adam_run(th0):
            def step(carry, _):
                th, m, v, i = carry
                g = grad9(th) * scale
                g = jnp.where(jnp.isfinite(g), g, 0.0)
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                mh = m / (1 - 0.9 ** (i + 1)); vh = v / (1 - 0.999 ** (i + 1))
                th = jnp.clip(th + lr * scale * mh / (jnp.sqrt(vh) + 1e-8), lo + 1e-9, hi - 1e-9)
                return (th, m, v, i + 1), None
            (th, _, _, _), _ = jax.lax.scan(step, (th0, jnp.zeros(9), jnp.zeros(9), 0), None, length=n_steps)
            return th, logl9(th)
        return jax.vmap(adam_run)(th0s)

    t0 = time.perf_counter()
    ths, finals = adam_all(cand[top]); jax.block_until_ready(finals)
    T["adam_s"] = time.perf_counter() - t0
    finals = jnp.where(jnp.isfinite(finals), finals, -jnp.inf)
    best = int(jnp.argmax(finals)); th9 = ths[best]
    # conditional t_c: phase-marginalised likelihood on the window grid
    fsl_p = lk.make_fastslow_likelihood(b["d"], b["fs"], b["df"], b["psd"], lisa, t0=b["t0"],
                                        phase_marginalized=True, time_marginalized=False)
    t0 = time.perf_counter()
    tcs = trigger_tc + jnp.arange(window[0], window[1] + tc_step / 2, tc_step)
    p11 = base.at[idx9].set(th9)
    lt = jax.jit(jax.vmap(lambda tc: fsl_p.loglike(p11.at[5].set(tc))))(tcs)
    tc_best = float(tcs[int(jnp.argmax(lt))])
    T["tc_scan_s"] = time.perf_counter() - t0
    fid = np.asarray(p11.at[5].set(tc_best))
    return dict(fid=fid, logl_marg=float(finals[best]), logl_at_tc=float(jnp.max(lt)), times=T,
                scan_best=float(jnp.max(scores)))


# ---------------------------------------------------------------------------
# [rung 11] compiled search: data as ARGUMENTS (one compile per problem family) and the fast
# transfer on the full grid. Same likelihood as make_fastslow_likelihood(phase+time marg).
# ---------------------------------------------------------------------------

def make_searcher(fs, df, psd, lisa, window, trigger_tc, box, *, n_scan=16384, chunk=1024, n_starts=64,
                  n_steps=400, lr=3e-3, tc_step=0.1):
    import fast_response as fr
    from mbhb_ns.likelihood import log_i0
    lc = fr.lisa_consts(lisa)
    fs = jnp.asarray(fs); S = jnp.asarray(psd)
    dts = jnp.asarray(np.arange(window[0], window[1] + 0.5 * tc_step, tc_step))
    n_tc = dts.shape[0]
    idx9 = jnp.asarray([N11.index(n) for n in NAMES9])
    lo = jnp.asarray([box[n][0] for n in NAMES9]); hi = jnp.asarray([box[n][1] for n in NAMES9]); scale = hi - lo

    def signal(th9, tc):
        p = jnp.zeros(11).at[idx9].set(th9).at[5].set(tc)
        P, X = fr.templates_fast(p, fs, lc)
        c, psi = p[3], p[10]
        ap, ax = 0.5 * (1 + c ** 2), -1j * c
        c2, s2 = jnp.cos(2 * psi), jnp.sin(2 * psi)
        return 10.0 ** (-p[2]) * ((ap * c2 - ax * s2) * P + (ap * s2 + ax * c2) * X)

    def ll_marg(th9, dorig, dd):
        """phase+time marginalised; dorig = d * conj(origin) (data moved to the absolute convention)."""
        s = signal(th9, trigger_tc)
        g = 4.0 * df * jnp.sum(jnp.conj(s) * dorig / S, axis=1)
        z = jnp.exp(2j * jnp.pi * dts[:, None] * fs[None, :]) @ g
        hh = 4.0 * df * jnp.sum(jnp.abs(s) ** 2 / S)
        return jax.scipy.special.logsumexp(log_i0(jnp.abs(z))) - jnp.log(n_tc) - 0.5 * hh - 0.5 * dd

    def ll_tc(th9, tc, dorig, dd):
        s = signal(th9, tc)
        k = 4.0 * df * jnp.sum(jnp.conj(s) * dorig / S)
        return log_i0(jnp.abs(k)) - 0.5 * 4.0 * df * jnp.sum(jnp.abs(s) ** 2 / S) - 0.5 * dd

    scan_f = jax.jit(jax.vmap(ll_marg, in_axes=(0, None, None)))
    grad9 = jax.grad(ll_marg)

    @jax.jit
    def adam_all(th0s, dorig, dd):
        def adam_run(th0):
            def step(carry, _):
                th, m, v, i = carry
                g = grad9(th, dorig, dd) * scale
                g = jnp.where(jnp.isfinite(g), g, 0.0)
                m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
                mh = m / (1 - 0.9 ** (i + 1)); vh = v / (1 - 0.999 ** (i + 1))
                th = jnp.clip(th + lr * scale * mh / (jnp.sqrt(vh) + 1e-8), lo + 1e-9, hi - 1e-9)
                return (th, m, v, i + 1), None
            (th, _, _, _), _ = jax.lax.scan(step, (th0, jnp.zeros(9), jnp.zeros(9), 0), None, length=n_steps)
            return th, ll_marg(th, dorig, dd)
        return jax.vmap(adam_run)(th0s)

    tc_f = jax.jit(jax.vmap(ll_tc, in_axes=(None, 0, None, None)))

    def run(d, t0, key):
        T = {}
        dorig = jnp.asarray(d) * jnp.exp(-2j * jnp.pi * fs * t0)[:, None]
        dd = 4.0 * df * jnp.sum(jnp.abs(jnp.asarray(d)) ** 2 / S)
        t_ = time.perf_counter()
        cand = jax.random.uniform(key, (n_scan, 9)) * scale + lo
        sc = jnp.concatenate([scan_f(cand[i:i + chunk], dorig, dd) for i in range(0, n_scan, chunk)])
        sc = jnp.where(jnp.isfinite(sc), sc, -jnp.inf); top = jnp.argsort(sc)[-n_starts:]
        jax.block_until_ready(top); T["scan_s"] = time.perf_counter() - t_
        t_ = time.perf_counter(); ths, fin = adam_all(cand[top], dorig, dd); jax.block_until_ready(fin)
        T["adam_s"] = time.perf_counter() - t_
        fin = jnp.where(jnp.isfinite(fin), fin, -jnp.inf); th9 = ths[int(jnp.argmax(fin))]
        t_ = time.perf_counter()
        tcs = trigger_tc + dts
        lt = tc_f(th9, tcs, dorig, dd)
        tc_best = float(tcs[int(jnp.argmax(lt))]); T["tc_scan_s"] = time.perf_counter() - t_
        fid = np.asarray(jnp.zeros(11).at[idx9].set(th9).at[5].set(tc_best))
        return dict(fid=fid, logl_marg=float(jnp.max(fin)), logl_at_tc=float(jnp.max(lt)), times=T, scan_best=float(jnp.max(sc)))
    run.ll_marg, run.ll_tc, run.idx9 = ll_marg, ll_tc, idx9
    return run


# ---------------------------------------------------------------------------
# wide-window search (hours): the time scan by FFT on the uniform band grid, profiled over t
# ---------------------------------------------------------------------------

def make_searcher_fft(fs, df, psd, lisa, window, trigger_tc, box, *, n_fft=131072, n_scan=16384, chunk=256,
                      n_starts=64, n_steps=400, lr=3e-3, sky_prior="box"):
    """z(dt) = sum_k g_k exp(2 pi i f_k dt) on dt = m / (n_fft df) via one inverse FFT (fs = (k0 + j) df);
    ln L_prof(theta) = max_{dt in window} log I0|z| - hh/2 - dd/2. sky_prior "sphere": scan draws sin(beta)
    uniform. Returns run(d, t0, key) -> dict(fid (with t_c), ...)."""
    import fast_response as fr
    from mbhb_ns.likelihood import log_i0
    lc = fr.lisa_consts(lisa)
    fs_np = np.asarray(fs); fsj = jnp.asarray(fs_np); S = jnp.asarray(psd)
    j = np.rint(fs_np / df).astype(int); j -= j[0]
    assert np.allclose(fs_np, fs_np[0] + j * df), "band must be a uniform grid"
    dts = np.fft.fftfreq(n_fft, d=1.0) * (n_fft / (n_fft * df))      # m / (n_fft df), signed
    dts = np.where(np.arange(n_fft) < n_fft // 2, np.arange(n_fft), np.arange(n_fft) - n_fft) / (n_fft * df)
    win_mask = jnp.asarray((dts >= window[0]) & (dts <= window[1]))
    dts_j = jnp.asarray(dts); jj = jnp.asarray(j)
    idx9 = jnp.asarray([N11.index(n) for n in NAMES9])
    lo = jnp.asarray([box[n][0] for n in NAMES9]); hi = jnp.asarray([box[n][1] for n in NAMES9]); scale = hi - lo
    ib = NAMES9.index("beta")

    def signal(th9, tc):
        p = jnp.zeros(11).at[idx9].set(th9).at[5].set(tc)
        P, X = fr.templates_fast(p, fsj, lc)
        c, psi = p[3], p[10]
        ap, ax = 0.5 * (1 + c ** 2), -1j * c
        c2, s2 = jnp.cos(2 * psi), jnp.sin(2 * psi)
        return 10.0 ** (-p[2]) * ((ap * c2 - ax * s2) * P + (ap * s2 + ax * c2) * X)

    def zscan(th9, dorig):
        s = signal(th9, trigger_tc)
        g = 4.0 * df * jnp.sum(jnp.conj(s) * dorig / S, axis=1)
        full = jnp.zeros(n_fft, g.dtype).at[jj].set(g)
        return jnp.fft.ifft(full) * n_fft, s           # z(dt_m) up to a unit-modulus factor

    def ll_prof(th9, dorig, dd):
        z, s = zscan(th9, dorig)
        hh = 4.0 * df * jnp.sum(jnp.abs(s) ** 2 / S)
        return jnp.max(jnp.where(win_mask, log_i0(jnp.abs(z)), -jnp.inf)) - 0.5 * hh - 0.5 * dd

    def best_dt(th9, dorig):
        z, _ = zscan(th9, dorig)
        return dts_j[jnp.argmax(jnp.where(win_mask, jnp.abs(z), -1.0))]

    def ll_tc(th9, tc, dorig, dd):
        s = signal(th9, tc)
        k = 4.0 * df * jnp.sum(jnp.conj(s) * dorig / S)
        return log_i0(jnp.abs(k)) - 0.5 * 4.0 * df * jnp.sum(jnp.abs(s) ** 2 / S) - 0.5 * dd

    scan_f = jax.jit(jax.vmap(ll_prof, in_axes=(0, None, None)))
    grad9 = jax.grad(ll_prof)

    @jax.jit
    def adam_all(th0s, dorig, dd):
        def adam_run(th0):
            def step(carry, _):
                th, m, v, i = carry
                g = grad9(th, dorig, dd) * scale
                g = jnp.where(jnp.isfinite(g), g, 0.0)
                m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
                mh = m / (1 - 0.9 ** (i + 1)); vh = v / (1 - 0.999 ** (i + 1))
                th = jnp.clip(th + lr * scale * mh / (jnp.sqrt(vh) + 1e-8), lo + 1e-9, hi - 1e-9)
                return (th, m, v, i + 1), None
            (th, _, _, _), _ = jax.lax.scan(step, (th0, jnp.zeros(9), jnp.zeros(9), 0), None, length=n_steps)
            return th, ll_prof(th, dorig, dd)
        return jax.vmap(adam_run)(th0s)

    tc_f = jax.jit(jax.vmap(ll_tc, in_axes=(None, 0, None, None)))
    bdt = jax.jit(best_dt)

    def run(d, t0, key):
        T = {}
        dorig = jnp.asarray(d) * jnp.exp(-2j * jnp.pi * fsj * t0)[:, None]
        dd = 4.0 * df * jnp.sum(jnp.abs(jnp.asarray(d)) ** 2 / S)
        t_ = time.perf_counter()
        k1, k2 = jax.random.split(key)
        cand = jax.random.uniform(k1, (n_scan, 9)) * scale + lo
        if sky_prior == "sphere":
            cand = cand.at[:, ib].set(jnp.arcsin(jax.random.uniform(k2, (n_scan,), minval=-1.0, maxval=1.0)))
        sc = jnp.concatenate([scan_f(cand[i:i + chunk], dorig, dd) for i in range(0, n_scan, chunk)])
        sc = jnp.where(jnp.isfinite(sc), sc, -jnp.inf); top = jnp.argsort(sc)[-n_starts:]
        jax.block_until_ready(top); T["scan_s"] = time.perf_counter() - t_
        t_ = time.perf_counter(); ths, fin = adam_all(cand[top], dorig, dd); jax.block_until_ready(fin)
        T["adam_s"] = time.perf_counter() - t_
        fin = jnp.where(jnp.isfinite(fin), fin, -jnp.inf); th9 = ths[int(jnp.argmax(fin))]
        t_ = time.perf_counter()
        dt0 = float(bdt(th9, dorig))
        tcs = trigger_tc + dt0 + jnp.arange(-3.0, 3.0001, 0.02)
        lt = tc_f(th9, tcs, dorig, dd)
        tc_best = float(tcs[int(jnp.argmax(lt))]); T["tc_scan_s"] = time.perf_counter() - t_
        fid = np.asarray(jnp.zeros(11).at[idx9].set(th9).at[5].set(tc_best))
        return dict(fid=fid, logl_prof=float(jnp.max(fin)), logl_at_tc=float(jnp.max(lt)), times=T)
    return run
