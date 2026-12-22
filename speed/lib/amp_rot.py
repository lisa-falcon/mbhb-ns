"""Variant Lfrr: data-referenced polarisation-sphere chart (speed ladder rung 03c).

u = (log10_Mc, eta, chi1, chi2, lamL, betaL, rho, y1', y2', tau, y3')

  sky        (lamL, betaL): constellation frame at t_ref               (rotation)
  time       tau = t_c - Roemer - dt_lf(intrinsics)                     (shear)
  amplitude  rho = log10 R(sky, c, psi) - log10 dL                      (shear)
  sphere     y' = Rot(theta) y,  y ~ N(0, I_3),  s = y/|y| = (sqrt(1-c^2) cos 4psi_L,
             sqrt(1-c^2) sin 4psi_L, c); Rot(theta) is the minimal rotation taking
             the profile-ML state s*(intrinsics, sky, t_c) (closed form from the five
             inner products, amp_marg.jones_ml) to t = (-1, 0, 0). A rotation of the
             sphere for each fixed theta: |det| = 1, N(0, I) invariant.

Because Rot depends on the data, the map u -> x is evaluated inside the likelihood
(which computes the inner products anyway). The prior in u is data-free:
  intrinsics: uniform box;  sky: uniform (lambda, beta) box -> cos(betaL)/cos(beta);
  tau: t_c,SSB window indicator (needs dt_lf and the Roemer delay only);
  y': N(0, I_3);  rho: uniform on a FIXED range [RHO_LO, RHO_HI].
The log10 dL box indicator moves into the likelihood. Then
  ln Z = ln Z_u + ln((RHO_HI - RHO_LO) / (log10 dL_hi - log10 dL_lo)),
exactly, provided the likelihood is negligible outside [RHO_LO, RHO_HI] (rho is
log10 of the expected SNR scale: 0.01 dex costs ~12 nats here, the range is +-1.5 dex).

Swap (plane reflection): betaL -> -betaL, y2' -> -y2', y3' -> -y3' (t is fixed by it).
"""
import jax
import jax.numpy as jnp
import numpy as np

from mbhb_ns import likelihood as lk

import amp_marg

PI = float(np.pi)
T_TARGET = jnp.array([-1.0, 0.0, 0.0])
U_NAMES = ["log10_Mc", "eta", "chi1", "chi2", "lamL", "betaL", "rho", "y1", "y2", "tau", "y3"]
IMC, IETA, IC1, IC2, IL, IB, IR, IY1, IY2, IT, IY3 = range(11)


def rot_to_target(s):
    """Minimal rotation matrix M with M s = T_TARGET (Rodrigues); the antipodal
    point s = (1,0,0) uses the rotation by pi about z."""
    tt = T_TARGET.astype(s.dtype)
    v = jnp.cross(s, tt)
    cth = s @ tt
    K = jnp.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    den = jnp.where(1 + cth > 1e-9, 1 + cth, 1.0)
    M = jnp.eye(3) + K + K @ K / den
    return jnp.where(1 + cth > 1e-9, M, jnp.diag(jnp.array([-1.0, -1.0, 1.0], s.dtype)))


def make(frame, linear_free, response_amp, b, lisa, box, rho_range, pieces=None):
    """box: physical box (dict incl. log10_dL, tc, intrinsics). Returns dict with
    logprior(u), loglike(u), to_phys(u) -> params11, init(key, n), swap(u),
    lnZ_offset."""
    _, _, pieces_exact, aux = amp_marg.make(b, lisa, box["log10_dL"], n_c=4, n_p=4, n_gh=2)
    pieces = pieces or pieces_exact          # [rung 01] relative-binning override
    kh, dd = aux["kh"], aux["dd"]
    g_lo, g_hi = box["log10_dL"]
    tc_lo, tc_hi = box["tc"]
    rho_lo, rho_hi = rho_range
    intr = ["log10_Mc", "eta", "chi1", "chi2"]
    i_lo = jnp.asarray([box[n][0] for n in intr]); i_hi = jnp.asarray([box[n][1] for n in intr])
    log_norm = -(jnp.sum(jnp.log(i_hi - i_lo)) + jnp.log(2 * PI * PI) + jnp.log(tc_hi - tc_lo)
                 + jnp.log(rho_hi - rho_lo))
    truth = jnp.asarray(b["truth"])

    def _theta(u):
        lam, beta = frame.sky_from_L(u[IL], u[IB])
        tc = u[IT] + linear_free(u[IMC], u[IETA], u[IC1], u[IC2]) + frame.roemer(lam, beta)
        p = (truth.at[0].set(u[IMC]).at[1].set(u[IETA]).at[8].set(u[IC1]).at[9].set(u[IC2])
             .at[6].set(lam).at[7].set(beta).at[5].set(tc))
        return p, lam, beta, tc

    def _unit(c, psi, lam, beta):
        p4 = 4 * frame.psi_to_L(psi, lam, beta)
        s = jnp.sqrt(jnp.clip(1 - c ** 2, 0.0, None))
        return jnp.stack([s * jnp.cos(p4), s * jnp.sin(p4), c])

    def _amp(u, p, pc, lam, beta):
        cst, pst = amp_marg.state_from_jones(amp_marg.jones_ml(pc))
        M = rot_to_target(_unit(cst, pst, lam, beta))
        y = M.T @ jnp.stack([u[IY1], u[IY2], u[IY3]])
        s = y / jnp.linalg.norm(y)
        c = jnp.clip(s[2], -1.0, 1.0)
        psi_l = (jnp.arctan2(s[1], s[0]) % (2 * PI)) / 4
        psi = frame.psi_from_L(psi_l, lam, beta) % (PI / 2)
        g = response_amp.log10_R(lam, beta, c, psi) - u[IR]
        return c, psi, g

    def logprior(u):
        lam, beta = frame.sky_from_L(u[IL], u[IB])
        tc = u[IT] + linear_free(u[IMC], u[IETA], u[IC1], u[IC2]) + frame.roemer(lam, beta)
        th = jnp.stack([u[IMC], u[IETA], u[IC1], u[IC2]])
        inside = (jnp.all((th >= i_lo) & (th <= i_hi)) & (tc >= tc_lo) & (tc <= tc_hi)
                  & (u[IR] >= rho_lo) & (u[IR] <= rho_hi) & (jnp.abs(u[IB]) < PI / 2))
        y2 = u[IY1] ** 2 + u[IY2] ** 2 + u[IY3] ** 2
        lp = (log_norm + jnp.log(jnp.cos(u[IB])) - jnp.log(jnp.cos(beta))
              - 0.5 * y2 - 1.5 * jnp.log(2 * PI))
        return jnp.where(inside & jnp.all(jnp.isfinite(u)), lp, -jnp.inf)

    def loglike(u):
        p, lam, beta, tc = _theta(u)
        pc = pieces(p)
        c, psi, g = _amp(u, p, pc, lam, beta)
        kap, H = kh(pc, c, psi)
        A = 10.0 ** (-g)
        ll = lk.log_i0(A * kap) - 0.5 * A ** 2 * H - 0.5 * dd
        return jnp.where((g >= g_lo) & (g <= g_hi), ll, -jnp.inf)

    def to_phys(u):
        p, lam, beta, tc = _theta(u)
        c, psi, g = _amp(u, p, pieces(p), lam, beta)
        return p.at[2].set(g).at[3].set(c).at[10].set(psi)

    def init(key, n):
        ks = jax.random.split(key, 6)
        th = jax.random.uniform(ks[0], (n, 4)) * (i_hi - i_lo) + i_lo
        lam = jax.random.uniform(ks[1], (n,), minval=-PI, maxval=PI)
        beta = jax.random.uniform(ks[2], (n,), minval=-PI / 2, maxval=PI / 2)
        tc = jax.random.uniform(ks[3], (n,), minval=tc_lo, maxval=tc_hi)
        rho = jax.random.uniform(ks[4], (n,), minval=rho_lo, maxval=rho_hi)
        y = jax.random.normal(ks[5], (n, 3))
        lam_l, beta_l = jax.vmap(frame.sky_to_L)(lam, beta)
        tau = tc - jax.vmap(frame.roemer)(lam, beta) - jax.vmap(linear_free)(th[:, 0], th[:, 1], th[:, 2], th[:, 3])
        return jnp.column_stack([th, lam_l, beta_l, rho, y[:, 0], y[:, 1], tau, y[:, 2]])

    def swap(u):
        return u.at[IB].set(-u[IB]).at[IY2].set(-u[IY2]).at[IY3].set(-u[IY3])

    lnz_offset = float(np.log((rho_hi - rho_lo) / (g_hi - g_lo)))
    return dict(logprior=logprior, loglike=loglike, to_phys=to_phys, init=init, swap=swap,
                lnZ_offset=lnz_offset, u_names=U_NAMES)
