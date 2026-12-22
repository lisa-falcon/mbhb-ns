"""Two-source relative-binning likelihood for problem D (same cube, prior and phase marginalisation as model2).

Rows a in {P1, X1, P2, X2} (plus/cross response templates of each source). About fiducials fid1, fid2, per bin
r_a = a / a_fid is linear in f, and with the full-grid summaries (computed once, float64)
    A_a,k  = sum_bin w delta^k conj(a_fid) d             k = 0, 1
    C_ab,k = sum_bin w delta^k conj(a_fid) b_fid         k = 0, 1, 2   (all 10 pairs, incl. the source-1 x source-2 cross pairs)
every inner product of model2 (z_k, H_k, X = <g1, g2>) follows from the n_bins + 1 edge values of the 4 rows.
Edge templates use t_c RELATIVE to t_ref (fast_response.templates_rel: float32-safe); the common factor
exp(-2 pi i f t_ref) cancels in the ratios. Cube -> params is also done in relative time, so the whole per-call path
can run in float32."""
import jax
import jax.numpy as jnp
import numpy as np
import amp_marg
import fast_response as fr
import model2 as M
from mbhb_ns.constants import YEAR
from mbhb_ns.heterodyne import phase_binning


def to_params_rel(S, u, t_ref):
    """as model2.to_params, with tc relative to t_ref (small numbers: float32-safe)."""
    W = S.t_b - S.t_a; ta = S.t_a - t_ref; tb = S.t_b - t_ref
    t1 = ta + W * (1 - jnp.sqrt(1 - u[9]))
    t2 = t1 + u[19] * (tb - t1)

    def src(v, t_l):
        x = jnp.asarray(M.LO, u.dtype) + jnp.asarray(M.HI - M.LO, u.dtype) * v
        lam, beta = x[4], jnp.arcsin(x[5])
        tc = t_l + S.F.roemer(lam, beta).astype(u.dtype)
        z = jnp.zeros((), u.dtype)
        return jnp.stack([x[0], x[1], x[6], x[7], z, tc, lam, beta, x[2], x[3], x[8]])
    return src(u[:9], t1), src(u[10:19], t2)


_TF = {}


def _tmpl_fast(lc):
    """one compiled full-grid template function per LISA-constants set (RB2 rebuilds reuse it)."""
    key = tuple(sorted((k, float(v)) for k, v in lc.items() if np.isscalar(v)))
    if key not in _TF:
        _TF[key] = jax.jit(lambda p, f: fr.templates_fast(p, f, lc))
    return _TF[key]


class RB2:
    def __init__(self, S, d, fid1, fid2, t_ref, n_bins=256, chunk=512, afac=None):
        """afac(lmc, tc_rel, f, t_ref) [ovl chain model]: optional real per-source factor multiplying each template
        (turn-on x stationary-time taper, model_chain.Chain.afac); applied to the fiducial rows and the edge templates."""
        self.afac = afac
        fs = np.asarray(S.fs); w = np.asarray(S.w); d = np.asarray(d)
        edges, _ = phase_binning(fs, n_bins); edges[0], edges[-1] = fs[0], fs[-1]
        idx = np.clip(np.searchsorted(edges, fs, side="right") - 1, 0, n_bins - 1); delta = fs - edges[idx]
        tf = _tmpl_fast(S.lc)
        rows = []
        for fid in (fid1, fid2):
            P, X = [], []
            for i in range(0, len(fs), chunk):
                p_, x_ = tf(jnp.asarray(fid), jnp.asarray(fs[i:i + chunk])); P.append(np.asarray(p_)); X.append(np.asarray(x_))
            rows += [np.concatenate(P), np.concatenate(X)]
        R = np.stack(rows)                                          # (4, N, 2) absolute-time fiducial rows
        if afac is not None:
            for k, fid in enumerate((fid1, fid2)):
                A = np.asarray(afac(float(fid[0]), float(fid[5]) - t_ref, jnp.asarray(fs), t_ref))[:, None]
                R[2 * k] = R[2 * k] * A; R[2 * k + 1] = R[2 * k + 1] * A

        def summ(vals, K):
            out = np.zeros((K, n_bins, 2), complex)
            for k in range(K):
                np.add.at(out[k], idx, vals * delta[:, None] ** k)
            return out
        self.A = np.stack([summ(w * np.conj(R[a]) * d, 2) for a in range(4)])                       # (4, 2, nb, 2)
        self.C = np.stack([np.stack([summ(w * np.conj(R[a]) * R[b], 3) for b in range(4)]) for a in range(4)])  # (4, 4, 3, nb, 2)
        fe = jnp.asarray(edges)
        # per-source reference times = the fiducial merger times: edge phases stay O(1) near the fiducial (float32)
        self.t_src = [float(fid1[5]), float(fid2[5])]
        Re = []
        for fid, tk in zip((fid1, fid2), self.t_src):
            fr_ = np.asarray(fid, float).copy(); fr_[5] -= tk
            Pe, Xe = fr.templates_rel(jnp.asarray(fr_), fe, S.lc, tk)
            if afac is not None:
                Ae = np.asarray(afac(float(fid[0]), float(fid[5]) - t_ref, fe, t_ref))[:, None]; Pe, Xe = Pe * Ae, Xe * Ae
            Re += [np.asarray(Pe), np.asarray(Xe)]
        Re = np.stack(Re)                                           # (4, nb+1, 2)
        live = np.abs(Re) > 1e-6 * np.abs(Re).max(axis=(1, 2), keepdims=True)
        self.live = live; self.sR = np.where(live, Re, 1.0)
        self.edges = edges; self.inv_w = 1.0 / np.diff(edges); self.t_ref = float(t_ref); self.S = S; self.n_bins = n_bins

    def aux(self, dtype=jnp.float32):
        c = jnp.complex64 if dtype == jnp.float32 else jnp.complex128
        # per-source reference times as DATA (not trace constants): one compiled program serves any fiducials
        return dict(A=jnp.asarray(self.A, c), C=jnp.asarray(self.C, c), sR=jnp.asarray(self.sR, c), live=jnp.asarray(self.live),
                    fe=jnp.asarray(self.edges, dtype), inv_w=jnp.asarray(self.inv_w, dtype)[:, None],
                    dt_src=jnp.asarray([tk - self.t_ref for tk in self.t_src], dtype),
                    tyr_src=jnp.asarray([tk / YEAR for tk in self.t_src], dtype))

    def pieces(self, u, aux):
        return self.pieces_p(*to_params_rel(self.S, u, self.t_ref), aux)

    def loglike_p(self, p1, p2, aux, dd):
        z1, z2, H1, H2, X = self.pieces_p(p1, p2, aux)
        return -0.5 * (dd + H1 + H2) + M.marg_phi2(z1, z2, X)

    def KG(self, p1, p2, aux):
        """amplitude-free part: K = <a, d> (4,), G = <a, b> (4, 4) for rows a, b in {P1, X1, P2, X2}.
        p1, p2: params11 with t_c RELATIVE to t_ref (only Mc, eta, spins, sky, t_c are used)."""
        S = self.S
        Re = []
        for k, p in enumerate((p1, p2)):
            q = p.at[5].set(p[5] - aux["dt_src"][k])                             # tc relative to this source's reference
            Pe, Xe = fr.templates_rel(q, aux["fe"], S.lc, aux["tyr_src"][k] * YEAR)
            if self.afac is not None:
                Ae = self.afac(p[0], p[5], aux["fe"], self.t_ref)[:, None].astype(Pe.real.dtype); Pe, Xe = Pe * Ae, Xe * Ae
            Re += [Pe, Xe]
        r = jnp.where(aux["live"], jnp.stack(Re) / aux["sR"], 0.0)              # (4, nb+1, 2)
        r0 = r[:, :-1]; r1 = (r[:, 1:] - r[:, :-1]) * aux["inv_w"]
        K = jnp.sum(jnp.conj(r0) * aux["A"][:, 0] + jnp.conj(r1) * aux["A"][:, 1], axis=(1, 2))
        C = aux["C"]
        G = (jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r0), r0, C[:, :, 0])
             + jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r0), r1, C[:, :, 1])
             + jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r1), r0, C[:, :, 1])
             + jnp.einsum("anc,bnc,abnc->ab", jnp.conj(r1), r1, C[:, :, 2]))
        return K, G

    @staticmethod
    def zHX(K, G, amps):
        """amps = ((log10_dL, cos_iota, psi) of source 1, same of source 2) -> z1, z2, H1, H2, X."""
        cs = []
        for g, ci, ps in amps:
            al, ga = amp_marg._alpha_gamma(ci, ps); cs.append(10.0 ** (-g) * jnp.stack([al, ga]))
        c = jnp.concatenate(cs)                                                 # g_k = c[2k] P_k + c[2k+1] X_k
        z1 = jnp.conj(c[0]) * K[0] + jnp.conj(c[1]) * K[1]
        z2 = jnp.conj(c[2]) * K[2] + jnp.conj(c[3]) * K[3]
        q = lambda i, j: jnp.conj(c[i]) * c[j] * G[i, j]
        H1 = jnp.real(q(0, 0) + q(1, 1) + 2 * q(0, 1)); H2 = jnp.real(q(2, 2) + q(3, 3) + 2 * q(2, 3))
        X = q(0, 2) + q(0, 3) + q(1, 2) + q(1, 3)
        return z1, z2, H1, H2, X

    def pieces_p(self, p1, p2, aux):
        """p1, p2: params11 with t_c RELATIVE to t_ref."""
        K, G = self.KG(p1, p2, aux)
        return self.zHX(K, G, ((p1[2], p1[3], p1[10]), (p2[2], p2[3], p2[10])))

    def loglike(self, u, aux, dd):
        z1, z2, H1, H2, X = self.pieces(u, aux)
        return -0.5 * (dd + H1 + H2) + M.marg_phi2(z1, z2, X)
