"""Amplitude-sector marginalised likelihood (speed ladder rung 03b).

For a (2,2) signal, given (intrinsics, sky, t_c) the model is

    s = A e^{2 i phi} [ alpha(c, psi) P + gamma(c, psi) X ],     A = 1/dL (code units)

with P = T+ h22, X = Tx h22 (the cache's transfer functions times the kernel),
alpha = a+ cos2psi - ax sin2psi, gamma = a+ sin2psi + ax cos2psi, a+ = (1+c^2)/2,
ax = -i c (mbhb_ns.likelihood._assemble). Everything the likelihood needs is in
five inner products:

    kP = <P, d>, kX = <X, d>  (complex matched filters, 4 df sum conj(.) d / S)
    GPP, GXX (real), GPX = 4 df sum conj(P) X / S (complex)

    kappa(c, psi) = conj(alpha) kP + conj(gamma) kX
    H(c, psi)     = |alpha|^2 GPP + |gamma|^2 GXX + 2 Re(conj(alpha) gamma GPX)
    log L         = log I0(A |kappa|) - A^2 H / 2 - (d|d)/2     (phase marginalised)

The prior of reference A on (log10 dL, c, psi) is uniform on the box; we integrate
it out exactly up to quadrature:
    sphere (c, 4 psi): Gauss-Legendre in c x trapezoid in 4 psi (periodic: spectral)
    amplitude A:       Gauss-Hermite around the peak A* = |kappa| / H, sd 1/sqrt(H)
                       (the peak is a ~0.5 % Gaussian at SNR ~ 200), with the
                       log10 dL prior's Jacobian 1 / (A ln 10) and the box indicator.

So NS samples only (intrinsics, sky, t_c) with the same box prior; ln Z is
unchanged. (dL, c, psi) are drawn afterwards from the exact conditional
(`conditional_draws`).
"""
import jax
import jax.numpy as jnp
import numpy as np

from mbhb_ns import likelihood as lk

LN10 = float(np.log(10.0))


def _grids(n_c, n_p, n_gh):
    xc, wc = np.polynomial.legendre.leggauss(n_c)                 # c in (-1, 1)
    p4 = (np.arange(n_p) + 0.5) * 2 * np.pi / n_p                 # 4 psi in (0, 2 pi)
    C, P4 = np.meshgrid(xc, p4, indexing="ij")
    # normalised measure: (1/2) dc x (1/2pi) d(4psi)
    logw = np.log(np.outer(wc / 2, np.full(n_p, 1.0 / n_p)))
    xg, wg = np.polynomial.hermite.hermgauss(n_gh)
    return (jnp.asarray(C.ravel()), jnp.asarray(P4.ravel() / 4), jnp.asarray(logw.ravel()),
            jnp.asarray(xg), jnp.asarray(np.log(wg) + xg ** 2))


def _alpha_gamma(c, psi):
    ap, ax = 0.5 * (1 + c ** 2), -1j * c
    c2, s2 = jnp.cos(2 * psi), jnp.sin(2 * psi)
    return ap * c2 - ax * s2, ap * s2 + ax * c2


def make(b, lisa, dl_box, n_c=48, n_p=48, n_gh=10):
    """b: problem_a.band_and_data(); dl_box: (lo, hi) of log10 dL.
    Returns (loglike_marg(params11), loglike_full(params11), pieces(params11))."""
    fsl = lk.make_fastslow_likelihood(b["d"], b["fs"], b["df"], b["psd"], lisa, t0=b["t0"],
                                      phase_marginalized=True, time_marginalized=False)
    fs = jnp.asarray(b["fs"])
    d = jnp.asarray(b["d"])
    S = jnp.asarray(b["psd"])
    df = b["df"]
    origin = jnp.exp(2j * jnp.pi * fs * b["t0"])[:, None]
    dd = 4 * df * jnp.sum(jnp.abs(d) ** 2 / S)
    C, PSI, LOGW, XG, LWG = _grids(n_c, n_p, n_gh)
    a_lo, a_hi = 10.0 ** (-dl_box[1]), 10.0 ** (-dl_box[0])
    log_dlvol = jnp.log(dl_box[1] - dl_box[0])

    def pieces(params):
        cache = fsl.generate_cache(jnp.asarray(params))
        P = cache["t_plus"] * cache["h22"][:, None] * origin
        X = cache["t_cross"] * cache["h22"][:, None] * origin
        ip = lambda a, bb: 4 * df * jnp.sum(jnp.conj(a) * bb / S)
        return ip(P, d), ip(X, d), jnp.real(ip(P, P)), jnp.real(ip(X, X)), ip(P, X)

    def _kh(pc, c, psi):
        kP, kX, gpp, gxx, gpx = pc
        al, ga = _alpha_gamma(c, psi)
        kap = jnp.abs(jnp.conj(al) * kP + jnp.conj(ga) * kX)
        H = jnp.abs(al) ** 2 * gpp + jnp.abs(ga) ** 2 * gxx + 2 * jnp.real(jnp.conj(al) * ga * gpx)
        return kap, H

    def loglike_full(params):
        """Unmarginalised in (dL, c, psi) (phase marginalised): the algebra check."""
        kap, H = _kh(pieces(params), params[3], params[10])
        A = 10.0 ** (-params[2])
        return lk.log_i0(A * kap) - 0.5 * A ** 2 * H - 0.5 * dd

    def _log_amp_integral(kap, H):
        """log of (1/Dlog10dL) int dlog10dL exp(log I0(A kap) - A^2 H/2) over the box."""
        sig = 1.0 / jnp.sqrt(H)
        a0 = kap / H
        A = a0[..., None] + jnp.sqrt(2.0) * sig[..., None] * XG
        ok = (A > a_lo) & (A < a_hi)
        Asafe = jnp.where(ok, A, a0[..., None])
        lf = (lk.log_i0(Asafe * kap[..., None]) - 0.5 * Asafe ** 2 * H[..., None]
              - jnp.log(Asafe * LN10) + jnp.log(jnp.sqrt(2.0) * sig[..., None]) + LWG)
        lf = jnp.where(ok, lf, -jnp.inf)
        return jax.scipy.special.logsumexp(lf, axis=-1) - log_dlvol

    def loglike_marg(params):
        kap, H = _kh(pieces(params), C, PSI)
        return jax.scipy.special.logsumexp(LOGW + _log_amp_integral(kap, H)) - 0.5 * dd

    return loglike_marg, loglike_full, pieces, dict(kh=_kh, amp=_log_amp_integral, dd=dd,
                                                     a_box=(a_lo, a_hi))


def conditional_draws(key, pc, kh, dl_box, n_prop=4096):
    """One exact draw of (log10 dL, c, psi) from p(dL, c, psi | rest, data) by
    sampling-importance-resampling: proposal = uniform (c, psi) x Gaussian in A
    at the conditional peak, weights = exact target / proposal."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    c = jax.random.uniform(k1, (n_prop,), minval=-1.0, maxval=1.0)
    psi = jax.random.uniform(k2, (n_prop,), minval=0.0, maxval=jnp.pi / 2)
    kap, H = kh(pc, c, psi)
    sig = 1.0 / jnp.sqrt(H)
    A = kap / H + 2.0 * sig * jax.random.normal(k3, (n_prop,))        # widened proposal
    a_lo, a_hi = 10.0 ** (-dl_box[1]), 10.0 ** (-dl_box[0])
    ok = (A > a_lo) & (A < a_hi)
    As = jnp.where(ok, A, 1.0)
    logt = lk.log_i0(As * kap) - 0.5 * As ** 2 * H - jnp.log(As)          # target in A (1/A prior)
    logq = -0.5 * ((As - kap / H) / (2.0 * sig)) ** 2 - jnp.log(2.0 * sig)
    lw = jnp.where(ok, logt - logq, -jnp.inf)
    i = jax.random.categorical(k4, lw)
    w = jnp.exp(lw - jnp.max(lw))
    ess = jnp.sum(w) ** 2 / jnp.sum(w ** 2)
    return -jnp.log10(As[i]), c[i], psi[i], ess


# ---------------------------------------------------------------------------
# profile-ML polarisation state (closed form) on the sampling sphere
# ---------------------------------------------------------------------------

def jones_ml(pc):
    """Jones vector (alpha, gamma) of the profile-ML polarisation state:
    maximises |v^H k|^2 / (v^H G v) over complex v  =>  v ∝ G^{-1} k."""
    kP, kX, gpp, gxx, gpx = pc
    G = jnp.array([[gpp, gpx], [jnp.conj(gpx), gxx]])
    return jnp.linalg.solve(G, jnp.array([kP, kX]))


def state_from_jones(v):
    """(c, psi) in (-1,1) x (0, pi/2) with (alpha, gamma)(c, psi) ∝ v.
    Stokes of J = Rot(2 psi) (a+, -i c):  Q + iU = e^{4 i psi} (1-c^2)^2/4,
    V = 2 Im(conj(alpha) gamma) = -2 a+ c ... normalised by I = (a+^2 + c^2)."""
    al, ga = v[0], v[1]
    I = jnp.abs(al) ** 2 + jnp.abs(ga) ** 2
    Q = jnp.abs(al) ** 2 - jnp.abs(ga) ** 2
    U = 2 * jnp.real(jnp.conj(al) * ga)
    V = 2 * jnp.imag(jnp.conj(al) * ga)
    f = V / I                                   # = -4c(1+c^2) / (1 + 6c^2 + c^4)
    s = jnp.where(jnp.abs(f) > 1e-12, (-1 + jnp.sqrt(jnp.clip(1 - f ** 2, 0.0, None))) / jnp.where(jnp.abs(f) > 1e-12, f, 1.0), 0.0)
    c = jnp.tan(0.5 * jnp.arcsin(jnp.clip(s, -1.0, 1.0)))
    psi = (jnp.arctan2(U, Q) % (2 * jnp.pi)) / 4
    return c, psi


def state_unit_stable(v):
    """[rung 02 fix] the profile-ML state as (c, cos 4psi, sin 4psi), well conditioned in float32 at the
    poles (c -> +-1). Same function as state_from_jones in exact arithmetic:
      eps = 1 - |V/I| = (Q^2 + U^2) / (I (I + |V|))          (no cancellation)
      f = V/I = -2S/(1+S^2), c = tan(chi'), S = sin 2chi'
      near the poles (eps < 1/2): a = 1 - |S| = (-eps + sqrt(2 eps - eps^2)) / (1 - eps),
                                  eta = arcsin(sqrt(a/2)) = pi/4 - |chi'|, |c| = (1 - tan eta)/(1 + tan eta)
      otherwise:                  S = -f / (1 + sqrt(1 - f^2)), c = tan(arcsin(S)/2)
    sign(c) = sign(S) = -sign(V)."""
    al, ga = v[0], v[1]
    aa, gg = jnp.abs(al) ** 2, jnp.abs(ga) ** 2
    I = aa + gg
    Q = aa - gg
    cr = jnp.conj(al) * ga
    U, V = 2 * jnp.real(cr), 2 * jnp.imag(cr)
    qu2 = Q * Q + U * U
    eps = qu2 / (I * (I + jnp.abs(V)))
    sgn = jnp.where(V > 0, -1.0, 1.0)
    e_ = jnp.clip(eps, 0.0, 0.5)
    a = (-e_ + jnp.sqrt(2 * e_ - e_ * e_)) / (1 - e_)
    t = jnp.tan(jnp.arcsin(jnp.sqrt(jnp.clip(a / 2, 0.0, 1.0))))
    c_pole = sgn * (1 - t) / (1 + t)
    one_m_c2_pole = 4 * t / (1 + t) ** 2
    f = V / I
    S = -f / (1 + jnp.sqrt(jnp.clip(1 - f * f, 0.0, None)))
    c_eq = jnp.tan(0.5 * jnp.arcsin(jnp.clip(S, -1.0, 1.0)))
    pole = eps < 0.5
    c = jnp.where(pole, c_pole, c_eq)
    one_m_c2 = jnp.where(pole, one_m_c2_pole, 1 - c_eq * c_eq)
    qu = jnp.sqrt(qu2)
    safe = qu > 0
    cos4 = jnp.where(safe, Q / jnp.where(safe, qu, 1.0), 1.0)
    sin4 = jnp.where(safe, U / jnp.where(safe, qu, 1.0), 0.0)
    return c, jnp.sqrt(jnp.clip(one_m_c2, 0.0, None)), cos4, sin4
