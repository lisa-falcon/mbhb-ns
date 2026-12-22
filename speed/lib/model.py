"""Functional single-event model for compiled refits (speed ladder rung 11).

Same mathematics as pipeline.build (amp_rot chart + rb relative binning + LinearFree +
ResponseAmp, relative times), but every event- or fiducial-dependent array travels in one
pytree `aux`, so the sampler program is compiled ONCE per (settings, dtype) and reused
across stages and events (speed-limit rung 11: "between-stage work was dispatch, not
arithmetic"). `Static` holds what is fixed per problem family (frequency grid, bin edges,
LISA-frame epoch, prior box). Checked against pipeline.build in aux/model_check.py.
"""
import jax
import jax.numpy as jnp
import numpy as np

import amp_marg
import amp_rot
import fast_response as fr
from lisa_frame import LisaFrame
from mbhb_ns import likelihood as lk
from mbhb_ns import response as resp
from mbhb_ns.constants import MSUN, YEAR
from mbhb_ns.heterodyne import phase_binning
from mbhb_ns.utils import t_of_frequency

PI = float(np.pi)
TWO_PI = 2 * PI
U = amp_rot.U_NAMES
IMC, IETA, IC1, IC2, IL, IB, IR, IY1, IY2, IT, IY3 = range(11)


class Static:
    """Per problem family: band grid, bins, linear-free grid, frame, box (t_c relative to t_ref)."""

    def __init__(self, fs, df, t_ref, box, lisa, n_bins=256, n_lf=256, n_q=16, tau_halfwidth=1000.0, rho_halfwidth=1.5,
                 sky_prior="box"):
        """sky_prior: "box" = uniform in (lambda, beta) (LDC / campaign); "sphere" = uniform on the sky
        (uniform in lambda, sin beta: the collaborator-SBI prior)."""
        self.sky_prior = sky_prior
        self.fs = np.asarray(fs); self.df = df; self.t_ref = float(t_ref); self.lisa = lisa
        self.lc = fr.lisa_consts(lisa)
        self.frame = LisaFrame(t_ref, psi_sign=-1)
        edges, _ = phase_binning(self.fs, n_bins)
        edges[0], edges[-1] = self.fs[0], self.fs[-1]
        self.edges = edges; self.n_bins = n_bins
        self.idx = np.clip(np.searchsorted(edges, self.fs, side="right") - 1, 0, n_bins - 1)
        self.delta = self.fs - edges[self.idx]
        self.fe = jnp.asarray(edges); self.inv_w = jnp.asarray(1.0 / np.diff(edges))[:, None]
        # [kernel prep] linear-free shift on the relative-binning EDGES (shares the edge waveform in the CUDA
        # kernel); weights = fiducial SNR^2 density per edge (make_aux)
        self.f_lf = jnp.asarray(edges); self.n_q = n_q
        self.box = {**box, "tc": (box["tc"][0] - t_ref, box["tc"][1] - t_ref)}
        intr = ["log10_Mc", "eta", "chi1", "chi2"]
        self.i_lo = np.array([box[n][0] for n in intr]); self.i_hi = np.array([box[n][1] for n in intr])
        self.g_lo, self.g_hi = box["log10_dL"]; self.tau_hw = tau_halfwidth; self.rho_hw = rho_halfwidth
        cube = [self.i_lo, self.i_hi]
        self.cube_lo = jnp.asarray(list(self.i_lo) + [-PI, -PI / 2, 0.0, -tau_halfwidth])     # rho slot filled by aux
        self.cube_wd = jnp.asarray(list(self.i_hi - self.i_lo) + [2 * PI, PI, 0.0, 2 * tau_halfwidth])
        self.lin = jnp.asarray([U.index(n) for n in ["log10_Mc", "eta", "chi1", "chi2", "lamL", "betaL", "rho", "tau"]])
        self.gi = jnp.asarray([U.index(n) for n in ["y1", "y2", "y3"]])
        self.sidx = jnp.asarray([U.index("betaL"), U.index("y2"), U.index("y3")])
        # [rung 11b] compiled once per family: fiducial templates (params as an argument) and the exact
        # likelihood on the full grid with the data as an argument
        lc = self.lc
        self.tmpl = jax.jit(lambda p, f: fr.templates_fast(p, f, lc))
        fsj, Sj = jnp.asarray(self.fs), None
        self.exact_v = None

    def set_psd(self, psd):
        """exact ln L (phase-marg, full grid, absolute t_c) compiled once: exact_v(P (n, 11), dorig, dd)."""
        lc, fsj, Sj, df = self.lc, jnp.asarray(self.fs), jnp.asarray(psd), self.df

        def ex(p, dorig, dd):
            P, X = fr.templates_fast(p, fsj, lc)
            ip = lambda a, bb: 4 * df * jnp.sum(jnp.conj(a) * bb / Sj)
            pc = (ip(P, dorig), ip(X, dorig), jnp.real(ip(P, P)), jnp.real(ip(X, X)), ip(P, X))
            kap, H = _kh(pc, p[3], p[10])
            A = 10.0 ** (-p[2])
            return lk.log_i0(A * kap) - 0.5 * A ** 2 * H - 0.5 * dd
        self.exact_v = jax.jit(jax.vmap(ex, in_axes=(0, None, None)))
        return self


def make_aux(st, b, fid, chunk=512):
    """Event data b + fiducial (absolute t_c, float64) -> pytree of arrays."""
    fs = st.fs; d = np.asarray(b["d"]); S = np.asarray(b["psd"]); df = st.df
    fid = np.asarray(fid, float)
    origin = np.exp(2j * np.pi * fs * b["t0"])[:, None]
    Pf, Xf = [], []
    fidj = jnp.asarray(fid)
    for i in range(0, len(fs), chunk):        # [rung 11b] st.tmpl compiled once per family (fid is an argument)
        p_, x_ = st.tmpl(fidj, jnp.asarray(fs[i:i + chunk])); Pf.append(np.asarray(p_)); Xf.append(np.asarray(x_))
    Pf0 = np.concatenate(Pf); Xf0 = np.concatenate(Xf)
    Pf = Pf0 * origin; Xf = Xf0 * origin
    al, ga = (np.asarray(x) for x in amp_marg._alpha_gamma(fid[3], fid[10]))
    sig = 10.0 ** (-fid[2]) * (al * Pf0 + ga * Xf0)              # fiducial signal (no origin), = resp.signal[:, :2]
    w = 4 * df / S

    def summ(vals, k_max=3):
        out = []
        for k in range(k_max):
            a = np.zeros((st.n_bins, 2), complex); np.add.at(a, st.idx, vals * st.delta[:, None] ** k); out.append(a)
        return np.stack(out)
    fid_rel = fid.copy(); fid_rel[5] -= st.t_ref
    Pe, Xe = map(np.asarray, fr.templates_rel(jnp.asarray(fid_rel), st.fe, st.lc, st.t_ref))
    tp, tx = 1e-6 * np.abs(Pe).max(), 1e-6 * np.abs(Xe).max()
    # linear-free weights and fiducial kernel
    pw = np.sum(np.abs(sig) ** 2 / S, axis=1)                      # SNR^2 density on the full grid
    wb = np.zeros(st.n_bins); np.add.at(wb, st.idx, pw)              # per bin
    wl = np.zeros(st.n_bins + 1); wl[:-1] += 0.5 * wb; wl[1:] += 0.5 * wb; wl /= wl.sum()   # per edge
    h_lf, _, k_lf = fr.h22_t_keep(jnp.asarray(fid_rel).at[5].set(0.0), st.f_lf)
    # response-amplitude quantile grid
    cum = np.cumsum(np.sum(np.abs(sig) ** 2 / S, 1)); cum /= cum[-1]
    fq = np.interp((np.arange(st.n_q) + 0.5) / st.n_q, cum, fs)
    tq = np.asarray(t_of_frequency(10 ** fid[0] * MSUN, fid[5], jnp.asarray(fq))) / YEAR
    psd_q = np.stack([np.interp(fq, fs, S[:, i]) for i in range(2)], 1) * 1e40
    aux = dict(A_P=summ(w * np.conj(Pf) * d, 2), A_X=summ(w * np.conj(Xf) * d, 2),
               C_PP=summ(w * np.abs(Pf) ** 2), C_XX=summ(w * np.abs(Xf) ** 2), C_PX=summ(w * np.conj(Pf) * Xf),
               sP=np.where(np.abs(Pe) > tp, Pe, 1.0), sX=np.where(np.abs(Xe) > tx, Xe, 1.0),
               liveP=(np.abs(Pe) > tp).astype(float), liveX=(np.abs(Xe) > tx).astype(float),
               lf_w=wl, lf_h=np.asarray(h_lf * k_lf), fq=fq, tq=tq, psd_q=psd_q,
               dd=np.array(4 * df * np.sum(np.abs(d) ** 2 / S)))
    aux = {k: jnp.asarray(v) for k, v in aux.items()}
    ra = log10_R(st, aux, fid[6], fid[7], fid[3], fid[10])
    rho_fid = float(ra - fid[2])
    aux["rho_lo"] = jnp.asarray(rho_fid - st.rho_hw); aux["rho_hi"] = jnp.asarray(rho_fid + st.rho_hw)
    return aux


def lnz_offset(st):
    return float(np.log(2 * st.rho_hw / (st.g_hi - st.g_lo)))


def linear_free(st, aux, mc, eta, c1, c2):
    p = jnp.zeros(11, mc.dtype).at[0].set(mc).at[1].set(eta).at[8].set(c1).at[9].set(c2)
    h, _, keep = fr.h22_t_keep(p, st.f_lf.astype(mc.dtype))
    z = h * keep * jnp.conj(aux["lf_h"])
    nz = jnp.abs(z) > 0
    z = jnp.where(nz, z, 1.0)
    dphi = jnp.unwrap(jnp.where(nz, jnp.angle(z), 0.0))
    w, f = aux["lf_w"], st.f_lf.astype(mc.dtype)
    fm = jnp.sum(w * f); pm = jnp.sum(w * dphi)
    bsl = jnp.sum(w * (f - fm) * (dphi - pm)) / jnp.sum(w * (f - fm) ** 2)
    dt = bsl / TWO_PI
    return jnp.where(jnp.isfinite(dt), dt, 0.0)


def log10_R(st, aux, lam, beta, c, psi):
    fp, fx = fr.transfer_pc(st.lc, lam, beta, aux["tq"], aux["fq"])
    ap, ac = 0.5 * (1 + c ** 2), -1j * c
    c2, s2 = jnp.cos(2 * psi), jnp.sin(2 * psi)
    hp, hc = ap * c2 - ac * s2, ap * s2 + ac * c2
    return 0.5 * jnp.log10(jnp.mean(jnp.sum(jnp.abs(fp * hp + fx * hc) ** 2 / aux["psd_q"], 1)))


def pieces(st, aux, p):
    Pe, Xe = fr.templates_rel(p, st.fe.astype(p.dtype), st.lc, st.t_ref)
    rP = aux["liveP"] * Pe / aux["sP"]; rX = aux["liveX"] * Xe / aux["sX"]
    inv_w = st.inv_w.astype(p.dtype)
    p0, p1 = rP[:-1], (rP[1:] - rP[:-1]) * inv_w
    x0, x1 = rX[:-1], (rX[1:] - rX[:-1]) * inv_w

    def gram(a0, a1, b0, b1, C):
        return jnp.sum(jnp.conj(a0) * b0 * C[0] + (jnp.conj(a0) * b1 + jnp.conj(a1) * b0) * C[1] + jnp.conj(a1) * b1 * C[2])
    kP = jnp.sum(jnp.conj(p0) * aux["A_P"][0] + jnp.conj(p1) * aux["A_P"][1])
    kX = jnp.sum(jnp.conj(x0) * aux["A_X"][0] + jnp.conj(x1) * aux["A_X"][1])
    return (kP, kX, jnp.real(gram(p0, p1, p0, p1, aux["C_PP"])), jnp.real(gram(x0, x1, x0, x1, aux["C_XX"])),
            gram(p0, p1, x0, x1, aux["C_PX"]))


def _kh(pc, c, psi):
    kP, kX, gpp, gxx, gpx = pc
    al, ga = amp_marg._alpha_gamma(c, psi)
    kap = jnp.abs(jnp.conj(al) * kP + jnp.conj(ga) * kX)
    H = jnp.abs(al) ** 2 * gpp + jnp.abs(ga) ** 2 * gxx + 2 * jnp.real(jnp.conj(al) * ga * gpx)
    return kap, H


def _theta(st, aux, u):
    F = st.frame
    lam, beta = F.sky_from_L(u[IL], u[IB])
    tc = u[IT] + linear_free(st, aux, u[IMC], u[IETA], u[IC1], u[IC2]) + F.roemer(lam, beta)
    p = (jnp.zeros(11, u.dtype).at[0].set(u[IMC]).at[1].set(u[IETA]).at[8].set(u[IC1]).at[9].set(u[IC2])
         .at[6].set(lam).at[7].set(beta).at[5].set(tc))
    return p, lam, beta, tc


def _amp(st, aux, u, pc, lam, beta):
    F = st.frame
    # [rung 02 fix] stable profile-ML state; L-frame azimuth = 4 psi - 4 shift (psi_sign = -1)
    cst, sq, c4, s4 = amp_marg.state_unit_stable(amp_marg.jones_ml(pc))
    d4 = 4 * F.psi_sign * F.psi_shift(lam, beta)
    cd, sd = jnp.cos(d4), jnp.sin(d4)
    M = amp_rot.rot_to_target(jnp.stack([sq * (c4 * cd - s4 * sd), sq * (s4 * cd + c4 * sd), cst]))
    y = M.T @ jnp.stack([u[IY1], u[IY2], u[IY3]])
    s = y / jnp.linalg.norm(y)
    c = jnp.clip(s[2], -1.0, 1.0)
    psi = F.psi_from_L((jnp.arctan2(s[1], s[0]) % TWO_PI) / 4, lam, beta) % (PI / 2)
    return c, psi, log10_R(st, aux, lam, beta, c, psi) - u[IR]


def loglike(st, aux, u):
    p, lam, beta, tc = _theta(st, aux, u)
    pc = pieces(st, aux, p)
    c, psi, g = _amp(st, aux, u, pc, lam, beta)
    kap, H = _kh(pc, c, psi)
    A = 10.0 ** (-g)
    ll = lk.log_i0(A * kap) - 0.5 * A ** 2 * H - 0.5 * aux["dd"]
    return jnp.where((g >= st.g_lo) & (g <= st.g_hi), ll, -jnp.inf)


def logprior(st, aux, u):
    F = st.frame
    lam, beta = F.sky_from_L(u[IL], u[IB])
    tc = u[IT] + linear_free(st, aux, u[IMC], u[IETA], u[IC1], u[IC2]) + F.roemer(lam, beta)
    th = jnp.stack([u[IMC], u[IETA], u[IC1], u[IC2]])
    tlo, thi = st.box["tc"]
    # explicit dtype: numpy constants are cached across float64 / float32 traces in one process
    inside = (jnp.all((th >= jnp.asarray(st.i_lo, u.dtype)) & (th <= jnp.asarray(st.i_hi, u.dtype))) & (tc >= tlo) & (tc <= thi)
              & (u[IR] >= aux["rho_lo"]) & (u[IR] <= aux["rho_hi"]) & (jnp.abs(u[IB]) < PI / 2))
    sky_norm = np.log(4 * PI) if st.sky_prior == "sphere" else np.log(2 * PI * PI)
    log_norm = -(float(np.sum(np.log(st.i_hi - st.i_lo))) + sky_norm + np.log(thi - tlo)) \
        - jnp.log(aux["rho_hi"] - aux["rho_lo"])
    y2 = u[IY1] ** 2 + u[IY2] ** 2 + u[IY3] ** 2
    # sky density on (lamL, betaL): box prior -> cos(betaL)/cos(beta); uniform sphere -> cos(betaL)
    sky = jnp.log(jnp.cos(u[IB])) - (0.0 if st.sky_prior == "sphere" else jnp.log(jnp.cos(beta)))
    lp = log_norm + sky - 0.5 * y2 - 1.5 * np.log(TWO_PI)
    return jnp.where(inside & jnp.all(jnp.isfinite(u)), lp, -jnp.inf)


def to_phys(st, aux, u):
    """-> params11 with t_c RELATIVE to t_ref."""
    p, lam, beta, tc = _theta(st, aux, u)
    c, psi, g = _amp(st, aux, u, pieces(st, aux, p), lam, beta)
    return p.at[2].set(g).at[3].set(c).at[10].set(psi)


def from_cube(st, aux, c):
    lo = st.cube_lo.astype(c.dtype).at[6].set(aux["rho_lo"]); wd = st.cube_wd.astype(c.dtype).at[6].set(aux["rho_hi"] - aux["rho_lo"])
    u = jnp.zeros(11, c.dtype).at[st.lin].set(lo + wd * c[st.lin])
    return u.at[st.gi].set(jax.scipy.special.ndtri(c[st.gi]))


def log_density(st, c, aux):
    u = from_cube(st, aux, c)
    lp = logprior(st, aux, u)
    wd = st.cube_wd.astype(c.dtype).at[6].set(aux["rho_hi"] - aux["rho_lo"])
    out = loglike(st, aux, u) + lp + jnp.sum(jnp.log(wd)) + jnp.sum(0.5 * u[st.gi] ** 2) + 1.5 * jnp.log(TWO_PI)
    return jnp.where(jnp.isfinite(lp) & jnp.isfinite(out), out, -jnp.inf)


def swap_cube(st, c):
    return c.at[st.sidx].set(1.0 - c[st.sidx])
