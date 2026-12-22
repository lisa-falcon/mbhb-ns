"""LISA-frame extrinsic chart for the MBHB likelihood (speed ladder, rung 03).

The SSB parameters (t_c, lambda, beta, psi) are replaced by their LISA-frame
counterparts at a FIXED reference epoch t_ref (the trigger time):

    t_L   = t_c - n(lambda, beta) . r_c(t_ref) / c     arrival time at the
                                                      constellation centre
    (lambda_L, beta_L) = R n                           sky in the constellation
                                                      frame (rows of R: e_x, e_y,
                                                      e_z = plane normal)
    psi_L = psi + s * delta(lambda, beta)              polarisation angle against
                                                      the L-frame (u, v) basis

Every piece is an exact bijection: the time map is a shear (Jacobian 1), the sky
map is a fixed rotation of the sphere (Jacobian cos beta_L / cos beta in angle
coordinates), and the psi map is a sky-dependent shift (Jacobian 1). Using r_c at
the fixed t_ref (instead of at t_c) keeps the time map an exact shear; the
difference is v_orbit/c * (t_c - t_ref) ~ 1e-4 * 100 s, far below the posterior
width.

Why: the sampled t_c of mbhb_ns is SSB time; its posterior ridges in lambda and
beta and the +50.4 s offset of the reflected sky mode are the SSB->LISA Romer delay
(speed/aux/coordinate_evidence). In this chart the reflected sky mode is the
reflection through the constellation plane, beta_L -> -beta_L.
"""

import jax
import jax.numpy as jnp
import numpy as np

import gw_response as gwr
from gw_response.single_link import uv_analytical

from mbhb_ns.constants import C_LIGHT, YEAR

PI = float(np.pi)


def constellation_frame(t_ref, lisa=None):
    """(r_c [m], R) at t_ref [s]: constellation centre and the rotation whose
    rows are the frame axes (e_x towards spacecraft 1, e_z the plane normal)."""
    lisa = lisa or gwr.LISA()
    pos = np.asarray(lisa.satellite_positions(
        time_in_years=np.atleast_1d(t_ref / YEAR)))[0]      # (3 xyz, 3 sc)
    p = pos.T                                               # (sc, xyz)
    r_c = p.mean(0)
    ez = np.cross(p[1] - p[0], p[2] - p[0])
    ez /= np.linalg.norm(ez)
    ex = p[0] - r_c
    ex -= ez * (ex @ ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    return r_c, np.stack([ex, ey, ez])


def nvec(lam, beta):
    cb = jnp.cos(beta)
    return jnp.stack([cb * jnp.cos(lam), cb * jnp.sin(lam), jnp.sin(beta)])


def angles(n):
    return jnp.arctan2(n[1], n[0]), jnp.arctan2(n[2], jnp.hypot(n[0], n[1]))


def _uv(lam, beta):
    u, v = uv_analytical(jnp.pi / 2 - beta, lam)
    return u[0], v[0]


class LisaFrame:
    """Forward/inverse maps between SSB and LISA-frame extrinsics."""

    # sign of the psi shift, fixed by test_psi_sign (tensor identity)
    PSI_SIGN = None

    def __init__(self, t_ref, lisa=None, psi_sign=+1):
        r_c, R = constellation_frame(t_ref, lisa)
        self.t_ref = float(t_ref)
        self.r_c = jnp.asarray(r_c)
        self.R = jnp.asarray(R)
        self.psi_sign = psi_sign

    # --- sky -------------------------------------------------------------
    def sky_to_L(self, lam, beta):
        return angles(self.R @ nvec(lam, beta))

    def sky_from_L(self, lam_l, beta_l):
        return angles(self.R.T @ nvec(lam_l, beta_l))

    # --- time ------------------------------------------------------------
    def roemer(self, lam, beta):
        """n . r_c / c [s]: t_c(SSB) - t_L."""
        return nvec(lam, beta) @ self.r_c / C_LIGHT

    # --- polarisation ----------------------------------------------------
    def psi_shift(self, lam, beta):
        """delta: angle of the L-frame u axis in the SSB (u, v) basis at the
        same physical sky point."""
        u, v = _uv(lam, beta)
        lam_l, beta_l = self.sky_to_L(lam, beta)
        u_l, _ = _uv(lam_l, beta_l)
        u_l = self.R.T @ u_l
        return jnp.arctan2(u_l @ v, u_l @ u)

    def psi_to_L(self, psi, lam, beta):
        return psi + self.psi_sign * self.psi_shift(lam, beta)

    def psi_from_L(self, psi_l, lam, beta):
        return psi_l - self.psi_sign * self.psi_shift(lam, beta)


def pol_tensors(psi, lam, beta, R=None):
    """(E+, Ex) as built by mbhb_ns.response for (psi, sky): hp/hc rotated by
    psi and contracted with e+(u,v), ex(u,v). With R given, (lam, beta) are
    L-frame angles and the basis is rotated back to the SSB."""
    u, v = _uv(lam, beta)
    if R is not None:
        u, v = R.T @ u, R.T @ v
    ep = jnp.outer(u, u) - jnp.outer(v, v)
    ex = jnp.outer(u, v) + jnp.outer(v, u)
    c2, s2 = jnp.cos(2 * psi), jnp.sin(2 * psi)
    # hp' = hp c2 - hc s2, hc' = hp s2 + hc c2  =>  coefficient of hp, hc
    return c2 * ep + s2 * ex, -s2 * ep + c2 * ex
