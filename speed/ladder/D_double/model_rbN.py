"""K-source generalisation of the two-source machinery (relative binning, phase marginalisation, Lfrr chart, moves).

Likelihood with explicit phases h_k = e^{i theta_k} g_k:
  ln L = -dd/2 - sum_k H_k/2 + sum_k Re(e^{-i theta_k} z_k) - sum_{j<k} Re(e^{-i theta_j} e^{i theta_k} X_jk),
  z_k = <g_k, d>, H_k = <g_k, g_k>, X_jk = <g_j, g_k>.
theta_1 is marginalised analytically (log I0 |z_1 - sum_{k>1} e^{i theta_k} X_1k|); the remaining K-1 phases numerically:
  K = 2: model2.marg_phi2 (1-D);  K = 3: marg_phi23 (2-D: 32x32 grid for the start, Newton, 12x12 Gauss-Hermite on the Laplace
  scale; a 32x32 periodic trapezoid when the integrand is broad)."""
import jax
import jax.numpy as jnp
import numpy as np
import amp_marg
import fast_response as fr
import model
import model2 as M
from mbhb_ns.constants import YEAR
from mbhb_ns.heterodyne import phase_binning
from mbhb_ns.likelihood import log_i0
from model_rb2 import _tmpl_fast

PI = float(np.pi); TWO_PI = 2 * PI
GH12_X, GH12_W = np.polynomial.hermite.hermgauss(12)


def _f23(t, z1, z2, z3, X12, X13, X23):
    e2, e3 = jnp.exp(1j * t[0]), jnp.exp(1j * t[1])
    return (log_i0(jnp.abs(z1 - e2 * X12 - e3 * X13)) + jnp.real(jnp.conj(e2) * z2) + jnp.real(jnp.conj(e3) * z3)
            - jnp.real(jnp.conj(e2) * e3 * X23))


def marg_phi23(z, X, n_grid=32, broad=150.0):
    """log (2 pi)^-2 int int exp f(theta_2, theta_3) for K = 3 (z (3,), X (3, 3) upper triangle used)."""
    z1, z2, z3 = z[0], z[1], z[2]; X12, X13, X23 = X[0, 1], X[0, 2], X[1, 2]
    rt = jnp.real(z2).dtype
    g = jnp.linspace(0, TWO_PI, n_grid, endpoint=False, dtype=rt)
    T2, T3 = jnp.meshgrid(g, g, indexing="ij")
    fg = jax.vmap(lambda a, b: _f23(jnp.stack([a, b]), z1, z2, z3, X12, X13, X23))(T2.ravel(), T3.ravel())
    m = fg.max(); trap = m + jnp.log(jnp.mean(jnp.exp(fg - m)))
    k = jnp.argmax(fg); x = jnp.stack([T2.ravel()[k], T3.ravel()[k]])
    f = lambda t: _f23(t, z1, z2, z3, X12, X13, X23)
    gr, he = jax.grad(f), jax.hessian(f)
    for _ in range(8):
        Hm = he(x); Hn = -(Hm + Hm.T) / 2 + 1e-8 * jnp.eye(2, dtype=rt)
        x = x + jnp.linalg.solve(Hn, gr(x))
    Hm = he(x); A = -(Hm + Hm.T) / 2 + 1e-8 * jnp.eye(2, dtype=rt)
    L = jnp.linalg.cholesky(jnp.linalg.inv(A))                                  # covariance^(1/2)
    gx, gw = jnp.asarray(GH12_X, rt), jnp.asarray(GH12_W, rt)
    U1, U2 = jnp.meshgrid(gx, gx, indexing="ij"); Wt = jnp.outer(gw, gw).ravel()
    U = jnp.stack([U1.ravel(), U2.ravel()], 1)                                   # (144, 2)
    pts = x[None, :] + jnp.sqrt(2.0) * U @ L.T
    fp = jax.vmap(f)(pts); mp = fp.max()
    gh = mp + jnp.log(jnp.sum(Wt * jnp.exp(fp - mp + jnp.sum(U ** 2, 1)))) + jnp.log(2.0 * jnp.abs(jnp.linalg.det(L))) - 2 * jnp.log(TWO_PI)
    sharp = jnp.minimum(jnp.abs(z2), jnp.abs(z3))
    return jnp.where(sharp < broad, trap, gh)


def marg_phi23_brute(z, X, n=1024):
    z1, z2, z3 = z[0], z[1], z[2]; X12, X13, X23 = X[0, 1], X[0, 2], X[1, 2]
    g = jnp.linspace(0, TWO_PI, n, endpoint=False)
    def row(a):
        fr_ = jax.vmap(lambda b: _f23(jnp.stack([a, b]), z1, z2, z3, X12, X13, X23))(g); m = fr_.max()
        return m + jnp.log(jnp.mean(jnp.exp(fr_ - m)))
    r = jax.lax.map(row, g); m = r.max()
    return m + jnp.log(jnp.mean(jnp.exp(r - m)))


def marg_phases(z, X):
    K = z.shape[0]
    if K == 1:
        return log_i0(jnp.abs(z[0]))
    if K == 2:
        return M.marg_phi2(z[0], z[1], X[0, 1])
    if K == 3:
        return marg_phi23(z, X)
    raise NotImplementedError(K)


def zHX(Kv, G, amps):
    """Kv (2K,) = <row, d>, G (2K, 2K) = <row_a, row_b>; amps K x (log10_dL, cos_iota, psi) -> z (K,), H (K,), X (K, K)."""
    cs = []
    for g, ci, ps in amps:
        al, ga = amp_marg._alpha_gamma(ci, ps); cs.append(10.0 ** (-g) * jnp.stack([al, ga]))
    c = jnp.concatenate(cs); K = len(amps)
    Cm = c.reshape(K, 2)
    z = jnp.sum(jnp.conj(Cm) * Kv.reshape(K, 2), 1)
    Gb = G.reshape(K, 2, K, 2)
    Xm = jnp.einsum("ja,jakb,kb->jk", jnp.conj(Cm), Gb, Cm)                      # (K, K) <g_j, g_k>
    H = jnp.real(jnp.diagonal(Xm))
    return z, H, Xm


def loglike_from(Kv, G, amps, dd):
    z, H, X = zHX(Kv, G, amps)
    return -0.5 * (dd + jnp.sum(H)) + marg_phases(z, X)


class RBN:
    """K-source relative binning (rows P_1, X_1, ..., P_K, X_K) about fiducials fids (absolute t_c)."""

    def __init__(self, S, d, fids, t_ref, n_bins=256, chunk=512, afac=None):
        self.afac, self.S, self.t_ref, self.n_bins, self.K = afac, S, float(t_ref), n_bins, len(fids)
        fs = np.asarray(S.fs); w = np.asarray(S.w); d = np.asarray(d)
        edges, _ = phase_binning(fs, n_bins); edges[0], edges[-1] = fs[0], fs[-1]
        idx = np.clip(np.searchsorted(edges, fs, side="right") - 1, 0, n_bins - 1); delta = fs - edges[idx]
        tf = _tmpl_fast(S.lc); rows = []
        for fid in fids:
            P, X = [], []
            for i in range(0, len(fs), chunk):
                p_, x_ = tf(jnp.asarray(fid), jnp.asarray(fs[i:i + chunk])); P.append(np.asarray(p_)); X.append(np.asarray(x_))
            P, X = np.concatenate(P), np.concatenate(X)
            if afac is not None:
                A = np.asarray(afac(float(fid[0]), float(fid[5]) - t_ref, jnp.asarray(fs), t_ref))[:, None]; P, X = P * A, X * A
            rows += [P, X]
        R = np.stack(rows); nr = len(rows)
        def summ(vals, Kk):
            out = np.zeros((Kk, n_bins, 2), complex)
            for k in range(Kk):
                np.add.at(out[k], idx, vals * delta[:, None] ** k)
            return out
        self.A = np.stack([summ(w * np.conj(R[a]) * d, 2) for a in range(nr)])
        self.C = np.stack([np.stack([summ(w * np.conj(R[a]) * R[b], 3) for b in range(nr)]) for a in range(nr)])
        fe = jnp.asarray(edges); self.t_src = [float(f[5]) for f in fids]; Re = []
        for fid, tk in zip(fids, self.t_src):
            fr_ = np.asarray(fid, float).copy(); fr_[5] -= tk
            Pe, Xe = fr.templates_rel(jnp.asarray(fr_), fe, S.lc, tk)
            if afac is not None:
                Ae = np.asarray(afac(float(fid[0]), float(fid[5]) - t_ref, fe, t_ref))[:, None]; Pe, Xe = Pe * Ae, Xe * Ae
            Re += [np.asarray(Pe), np.asarray(Xe)]
        Re = np.stack(Re)
        live = np.abs(Re) > 1e-6 * np.abs(Re).max(axis=(1, 2), keepdims=True)
        self.live = live; self.sR = np.where(live, Re, 1.0); self.edges = edges; self.inv_w = 1.0 / np.diff(edges)

    def aux(self, dtype=jnp.float32):
        c = jnp.complex64 if dtype == jnp.float32 else jnp.complex128
        return dict(A=jnp.asarray(self.A, c), C=jnp.asarray(self.C, c), sR=jnp.asarray(self.sR, c), live=jnp.asarray(self.live),
                    fe=jnp.asarray(self.edges, dtype), inv_w=jnp.asarray(self.inv_w, dtype)[:, None],
                    dt_src=jnp.asarray([tk - self.t_ref for tk in self.t_src], dtype), tyr_src=jnp.asarray([tk / YEAR for tk in self.t_src], dtype))

    def KG(self, ps, aux):
        Re = []
        for k, p in enumerate(ps):
            q = p.at[5].set(p[5] - aux["dt_src"][k])
            Pe, Xe = fr.templates_rel(q, aux["fe"], self.S.lc, aux["tyr_src"][k] * YEAR)
            if self.afac is not None:
                Ae = self.afac(p[0], p[5], aux["fe"], self.t_ref)[:, None].astype(Pe.real.dtype); Pe, Xe = Pe * Ae, Xe * Ae
            Re += [Pe, Xe]
        r = jnp.where(aux["live"], jnp.stack(Re) / aux["sR"], 0.0)
        r0 = r[:, :-1]; r1 = (r[:, 1:] - r[:, :-1]) * aux["inv_w"]
        Kv = jnp.sum(jnp.conj(r0) * aux["A"][:, 0] + jnp.conj(r1) * aux["A"][:, 1], axis=(1, 2))
        C = aux["C"]
        G = (jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r0), r0, C[:, :, 0]) + jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r0), r1, C[:, :, 1])
             + jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r1), r0, C[:, :, 1]) + jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r1), r1, C[:, :, 2]))
        return Kv, G


AUX_KEYS = ("lf_w", "lf_h", "fq", "tq", "psd_q", "rho_lo", "rho_hi")


class LfrrN:
    """K sources, each in the single-source Lfrr chart (model.py) with its own model.Static (per-source t_c box)."""

    def __init__(self, sts, rb, auxs, ordered=False):
        self.sts, self.rb, self.K = list(sts), rb, len(sts); self.NDIM = 11 * self.K
        self.ordered = ordered                       # shared t_c prior with t_c1 < t_c2 < ... (density outside is -inf)
        self.saux = [{k: a_[k] for k in AUX_KEYS} for a_ in auxs]
        self.lnz_offset = sum(model.lnz_offset(s_) for s_ in self.sts)

    def aux(self, dtype=jnp.float32):
        c = jnp.complex64 if dtype == jnp.float32 else jnp.complex128
        cast = lambda a_: jnp.asarray(a_, c) if jnp.iscomplexobj(a_) else jnp.asarray(a_, dtype)
        return dict(rb=self.rb.aux(dtype), s=[{k: cast(v) for k, v in a_.items()} for a_ in self.saux])

    def _phys(self, c, aux):
        us, ps, ls = [], [], []
        for k in range(self.K):
            st = self.sts[k]; a_ = aux["s"][k]
            u = model.from_cube(st, a_, c[11 * k: 11 * k + 11]); p, lam, beta, tc = model._theta(st, a_, u)
            us.append(u); ps.append(p); ls.append((lam, beta))
        Kv, G = self.rb.KG(ps, aux["rb"])
        amps, lp, ok = [], 0.0, True
        for k in range(self.K):
            st = self.sts[k]; a_ = aux["s"][k]; u = us[k]; lam, beta = ls[k]
            pc = (Kv[2 * k], Kv[2 * k + 1], jnp.real(G[2 * k, 2 * k]), jnp.real(G[2 * k + 1, 2 * k + 1]), G[2 * k, 2 * k + 1])
            ci, psi, g = model._amp(st, a_, u, pc, lam, beta)
            amps.append((g, ci, psi)); ps[k] = ps[k].at[2].set(g).at[3].set(ci).at[10].set(psi)
            wd = st.cube_wd.astype(c.dtype).at[6].set(a_["rho_hi"] - a_["rho_lo"])
            lp = lp + model.logprior(st, a_, u) + jnp.sum(jnp.log(wd)) + jnp.sum(0.5 * u[st.gi] ** 2) + 1.5 * jnp.log(TWO_PI)
            ok = ok & (g >= st.g_lo) & (g <= st.g_hi)
        return ps, Kv, G, amps, lp, ok

    def log_density(self, c, aux):
        ps, Kv, G, amps, lp, ok = self._phys(c, aux)
        out = loglike_from(Kv, G, amps, aux["dd"]) + lp
        if self.ordered:
            tcs = jnp.stack([p[5] for p in ps]); ok = ok & jnp.all(tcs[1:] > tcs[:-1])
        return jnp.where(ok & jnp.isfinite(lp) & jnp.isfinite(out), out, -jnp.inf)

    def prior_part(self, c, aux):
        return self._phys(c, aux)[4]

    def to_params(self, c, aux):
        return self._phys(c, aux)[0]

    def swap(self, c):
        """5K exact involutions (per source: R, Q1, Q2, Q1 R, Q2 R), selected by a fine bin of source 1's log10_Mc cube coordinate."""
        nopt = 5 * self.K
        which = jnp.mod(jnp.floor(c[0] * 2 ** 20), nopt)
        sidx = np.asarray(self.sts[0].sidx)
        def refl(c, o): return c.at[o + sidx].set(1.0 - c[o + sidx])
        def q1(c, o):
            u = c[o + model.IL]; q = jnp.floor(4 * u)
            return c.at[o + model.IL].set(jnp.clip(jnp.where(jnp.mod(q, 2) == 0, u + 0.25, u - 0.25), 0.0, 1.0))
        def q2(c, o):
            u = c[o + model.IL]; return c.at[o + model.IL].set(jnp.clip(jnp.where(u < 0.5, u + 0.5, u - 0.5), 0.0, 1.0))
        opts = []
        for k in range(self.K):
            o = 11 * k; opts += [refl(c, o), q1(c, o), q2(c, o), q1(refl(c, o), o), q2(refl(c, o), o)]
        return jnp.stack(opts)[which.astype(jnp.int32)]
