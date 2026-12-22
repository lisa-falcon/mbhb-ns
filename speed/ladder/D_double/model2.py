"""Two-source likelihood and simple cube parameterisation for problem D (first-answer version).

Cube u in [0,1]^20, 10 per source (k = 0 first, 1 second):
    log10_Mc U(5, 7), eta U(0.05, 0.25), chi1, chi2 U(-1, 1), lambda U(-pi, pi), sin(beta) U(-1, 1),
    log10_dL U(4, 5.5), cos_iota U(-1, 1), psi U(0, pi/2), time.
Time: LISA-frame arrival times t_L,k = tc_k - Roemer(sky_k) (the SSB tc vs sky ridge is the Roemer delay).
    Label switching is removed by ordering: t_L,1 < t_L,2, parameterised as (t_1, dt = t_L,2 - t_L,1 > 0), with prior
    uniform on the ordered triangle T_a <= t_1 < t_2 <= T_b:  t_1 = T_a + W (1 - sqrt(1 - u)),  dt = u' (T_b - t_1).
Phases: h_k = e^{i phi_k} g_k with g_k the phase-stripped template. With z_k = <g_k, d>, H_k = <g_k, g_k>, X = <g_1, g_2>:
    ln L(phi_1, phi_2) = -dd/2 - H_1/2 - H_2/2 + Re(e^{-i phi_1} (z_1 - e^{i phi_2} X)) + Re(e^{-i phi_2} z_2).
    phi_1 is marginalised analytically (log I0 |z_1 - e^{i phi_2} X|); phi_2 numerically (see marg_phi2).
Swap move: the exact LISA-plane reflection (beta_L -> -beta_L, psi_L -> -psi_L, cos_iota -> -cos_iota) of ONE source,
    chosen by the parity of a fine bin of source 1's log10_Mc cube coordinate (unchanged by either reflection, so the
    move is an exact volume-preserving involution of the cube)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import jax
import jax.numpy as jnp
import numpy as np
import amp_marg
import fast_response as fr
from lisa_frame import LisaFrame
from mbhb_ns.likelihood import log_i0

PI = float(np.pi)
LO = np.array([5.0, 0.05, -1.0, -1.0, -PI, -1.0, 4.0, -1.0, 0.0])
HI = np.array([7.0, 0.25, 1.0, 1.0, PI, 1.0, 5.5, 1.0, PI / 2])
NAMES = ["log10_Mc", "eta", "chi1", "chi2", "lambda", "sin_beta", "log10_dL", "cos_iota", "psi"]
NDIM = 20


class Setup:
    def __init__(self, fs, df, psd, lisa, tc0, t_a, t_b):
        self.fs, self.df = jnp.asarray(fs), float(df)
        self.w = jnp.asarray(4 * df / psd)                 # inner-product weights (N, 2)
        self.lc = fr.lisa_consts(lisa)
        self.F = LisaFrame(tc0, psi_sign=-1)
        self.t_a, self.t_b = float(t_a), float(t_b)


def ip(S, a, b):
    return jnp.sum(jnp.conj(a) * b * S.w)


def _src(S, v, t_l):
    """cube block (9,) + LISA-frame time -> params11 (log10_Mc, eta, log10_dL, cos_iota, phic=0, tc, lam, beta, chi1, chi2, psi)."""
    x = LO + (HI - LO) * v
    lam, beta = x[4], jnp.arcsin(x[5])
    tc = t_l + S.F.roemer(lam, beta)
    return jnp.array([x[0], x[1], x[6], x[7], 0.0, tc, lam, beta, x[2], x[3], x[8]])


def times(S, u):
    W = S.t_b - S.t_a
    t1 = S.t_a + W * (1 - jnp.sqrt(1 - u[9]))
    t2 = t1 + u[19] * (S.t_b - t1)
    return t1, t2


def to_params(S, u):
    t1, t2 = times(S, u)
    return _src(S, u[:9], t1), _src(S, u[10:19], t2)


def g_template(S, p):
    """phase-stripped template g (N, 2): <g, d> is the kappa of model._kh before the modulus."""
    P, X = fr.templates_fast(p, S.fs, S.lc)
    al, ga = amp_marg._alpha_gamma(p[3], p[10])
    return 10.0 ** (-p[2]) * (al * P + ga * X)


def pieces(S, u, d):
    p1, p2 = to_params(S, u)
    g1, g2 = g_template(S, p1), g_template(S, p2)
    return (ip(S, g1, d), ip(S, g2, d), jnp.real(ip(S, g1, g1)), jnp.real(ip(S, g2, g2)), ip(S, g1, g2))


def _f(phi, z1, z2, X):
    return log_i0(jnp.abs(z1 - jnp.exp(1j * phi) * X)) + jnp.real(jnp.exp(-1j * phi) * z2)


GH_X, GH_W = np.polynomial.hermite.hermgauss(16)


def marg_phi2(z1, z2, X, n_grid=256, broad=400.0):
    """log (1/2pi) int dphi2 exp f(phi2). Broad integrands (|z2| + |X| < broad): periodic trapezoid on n_grid points
    (exponentially accurate). Sharp: Newton from the grid maximum, then 16-point Gauss-Hermite on the Laplace scale."""
    rt = jnp.real(z2).dtype
    gx, gw = jnp.asarray(GH_X, rt), jnp.asarray(GH_W, rt)
    ph = jnp.linspace(0, 2 * PI, n_grid, endpoint=False, dtype=rt)
    fg = _f(ph, z1, z2, X)
    m = fg.max()
    trap = m + jnp.log(jnp.mean(jnp.exp(fg - m)))
    d1 = jax.grad(_f); d2 = jax.grad(d1)
    x = ph[jnp.argmax(fg)]
    for _ in range(8):
        x = x - d1(x, z1, z2, X) / jnp.minimum(d2(x, z1, z2, X), -1e-8)
    s = 1.0 / jnp.sqrt(jnp.maximum(-d2(x, z1, z2, X), 1e-8))
    pts = x + jnp.sqrt(2.0) * s * gx
    fp = _f(pts, z1, z2, X)
    mp = fp.max()
    gh = mp + jnp.log(jnp.sum(gw * jnp.exp(fp - mp + gx ** 2))) + jnp.log(jnp.sqrt(2.0) * s / (2 * PI))
    return jnp.where(jnp.abs(z2) + jnp.abs(X) < broad, trap, gh)


def marg_phi2_brute(z1, z2, X, n=1 << 16):
    ph = jnp.linspace(0, 2 * PI, n, endpoint=False)
    fg = _f(ph, z1, z2, X); m = fg.max()
    return m + jnp.log(jnp.mean(jnp.exp(fg - m)))


def loglike_p(S, p1, p2, d, dd):
    """exact ln L from two params11 (absolute t_c)."""
    g1, g2 = g_template(S, p1), g_template(S, p2)
    z1, z2, H1, H2, X = ip(S, g1, d), ip(S, g2, d), jnp.real(ip(S, g1, g1)), jnp.real(ip(S, g2, g2)), ip(S, g1, g2)
    return -0.5 * (dd + H1 + H2) + marg_phi2(z1, z2, X)


def loglike(S, u, d, dd):
    z1, z2, H1, H2, X = pieces(S, u, d)
    return -0.5 * (dd + H1 + H2) + marg_phi2(z1, z2, X)


def log_density(S, c, aux):
    """de_ns2 interface: cube c, aux = (d, dd). Uniform cube prior."""
    d, dd = aux
    return loglike(S, c, d, dd)


def _reflect_block(S, v):
    """exact LISA-plane reflection of one source's cube block (9 entries; the time entry is untouched)."""
    lo, span = jnp.asarray(LO, v.dtype), jnp.asarray(HI - LO, v.dtype)
    x = lo + span * v
    lam, beta = x[4], jnp.arcsin(x[5])
    lam_l, beta_l = S.F.sky_to_L(lam, beta)
    psi_l = S.F.psi_to_L(x[8], lam, beta)
    lam2, beta2 = S.F.sky_from_L(lam_l, -beta_l)
    psi2 = jnp.mod(S.F.psi_from_L(-psi_l, lam2, beta2), PI / 2)
    y = x.at[4].set(lam2.astype(v.dtype)).at[5].set(jnp.sin(beta2).astype(v.dtype)).at[7].set(-x[7]).at[8].set(psi2.astype(v.dtype))
    return (y - lo) / span


def swap(S, c):
    which = jnp.mod(jnp.floor(c[0] * 2 ** 20), 2)           # parity of a fine bin of source 1's log10_Mc (invariant)
    a = c.at[:9].set(_reflect_block(S, c[:9]))
    b = c.at[10:19].set(_reflect_block(S, c[10:19]))
    return jnp.where(which == 0, a, b)


def truth_cube(S, p1, p2):
    """params11 of the two injected sources -> cube (for checks)."""
    def blk(p):
        x = np.array([p[0], p[1], p[8], p[9], p[6], np.sin(p[7]), p[2], p[3], np.mod(p[10], PI / 2)])
        return (x - LO) / (HI - LO)
    tl = [float(p[5] - S.F.roemer(p[6], p[7])) for p in (p1, p2)]
    W = S.t_b - S.t_a
    u9 = 1 - (1 - (tl[0] - S.t_a) / W) ** 2
    u19 = (tl[1] - tl[0]) / (S.t_b - tl[0])
    return np.concatenate([blk(p1), [u9], blk(p2), [u19]])
