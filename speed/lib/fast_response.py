"""Fast, vectorised LISA A/E transfer functions for both polarisations.

Reproduces mbhb_ns.response._project(lisa, pi/2 - beta, lam, t, f, hp, hc)[:, :2] for
(hp, hc) = (1, 0) and (0, 1) -- i.e. gw_response's single-link response + 1.5-gen TDI
"AET" matrix, POLARIZATION_NORM = sqrt(2), wavevector k = -n_sky, (u, v) from
uv_analytical -- but evaluated directly over N paired (t_i, f_i) in one pass, sharing
everything polarisation-independent. Rigid analytic orbits only (build_lisa() default).

Per pair, with arms a_j (rescaled by L) ordered j = 12, 23, 31, 21, 32, 13 and
x = 2 pi f L / c  (LISA.x):
  G_j   = a_j.P.a_j / 2,  P = e/sqrt2                     (single_link.geometrical_factor,
                                                            polarization_tensors_PC)
  xi_j  = exp(i x (1 - k.a_j)/2) sinc(x (1 + k.a_j)/2)    (single_link.xi_k_no_G)
  D_j   = exp(-i x |a_j|)                                  (utils.arm_length_exponential)
  y_j   = x |a_j| D_j exp(-i x k.p_s(j)) xi_j G_j,         (single_link.single_link_response)
          p_s(j) = sats [1, 2, 3, 2, 3, 1] (position of the arm's first index)
  s_m   = 2i sin(mu_m) exp(-i mu_m),  mu_m = x (sqrt|a_m| + sqrt|a_m'|)/2   (tdi.sin_factors;
          NB the library takes sqrt of the arm *length*, reproduced here), m = 12|21, 23|32, 31|13
  X_i   = s_{i-1} [ y_i + D_i y_{i'} - y_{(i-1)'} - D_{(i-1)'} y_{i-1} ]   (tdi.tdi_XYZ_matrix,
          i' = reversed arm of i; rows X, Y, Z use i = 12, 23, 31)
  A, E  = (Z - X)/sqrt2, (X - 2Y + Z)/sqrt6               (constants.BasisTransformations)
The sqrt2 of POLARIZATION_NORM cancels the 1/sqrt2 of polarization_tensors_PC, so
g+ = ((a.u)^2 - (a.v)^2)/2, gx = (a.u)(a.v) are used directly.
"""
import jax
import jax.numpy as jnp

from mbhb_ns import response as resp
from mbhb_ns.constants import YEAR

jax.config.update("jax_enable_x64", True)


def lisa_consts(lisa):
    """Capture the constants of a gw_response LISA object (rigid orbits)."""
    assert lisa.orbit_approximant == "rigid", "fast_response reproduces rigid orbits only"
    return dict(L=float(lisa.armlength), AU=float(lisa.ps.AU), ecc=float(lisa.ecc),
                c=float(lisa.ps.light_speed))


def _positions(lc, t_years):
    """Satellite positions in metres, (N, 3 sats, 3 coords)
    (lisa.LISA_satellite_{x,y,z}_coordinate_analytical; alpha = 2 pi t, beta_s = 2 pi s/3)."""
    a = (2 * jnp.pi * t_years)[:, None]
    b = jnp.arange(3) * 2 * jnp.pi / 3
    R, e = lc["AU"], lc["ecc"]
    sa, ca, sb, cb = jnp.sin(a), jnp.cos(a), jnp.sin(b), jnp.cos(b)
    x = R * (ca + e * (sa * ca * sb - (1 + sa ** 2) * cb))
    y = R * (sa + e * (sa * ca * cb - (1 + ca ** 2) * sb))
    z = -jnp.sqrt(3) * R * e * jnp.cos(a - b)
    return jnp.stack([x, y, z], axis=-1)


def transfer_pc(lc, lam, beta, t_years, f):
    """(T+, Tx): each (N, 2) complex, channels (A, E); t_years, f paired (N,) arrays."""
    th = jnp.pi / 2 - beta
    st, ct, sp, cp = jnp.sin(th), jnp.cos(th), jnp.sin(lam), jnp.cos(lam)
    u = jnp.stack([ct * cp, ct * sp, -st])                      # uv_analytical
    v = jnp.stack([sp, -cp, 0.0 * lam])
    k = -jnp.stack([st * cp, st * sp, ct])                      # -unit_vec (bridge #2)

    L = lc["L"]
    m = _positions(lc, t_years)                                 # (N, 3 sats, 3) metres
    # rigid orbits: arm ji = -(arm ij) exactly in IEEE, so |a_ji| == |a_ij| bitwise and
    # g(a_ji) == g(a_ij); only the 12, 23, 31 arms are formed (arms_matrix_from_satellite_positions)
    a = (jnp.roll(m, -1, axis=1) - m) / L                       # (N, 3, 3): 12, 23, 31
    p = m / L
    x = (2 * jnp.pi * (f * L / lc["c"]))[:, None]               # LISA.x
    dot = lambda a_, b_: a_[..., 0] * b_[0] + a_[..., 1] * b_[1] + a_[..., 2] * b_[2]
    ka, kp = dot(a, k), dot(p, k)                               # (N, 3): k.a_ij, k.p_s
    au, av = dot(a, u), dot(a, v)
    alen = jnp.sqrt(jnp.sum(a * a, -1))

    cis = lambda ph: jax.lax.complex(jnp.cos(ph), jnp.sin(ph))  # exp(i ph), no complex exp
    D = cis(-x * alen)                                          # arm_length_exponential (= D_ji)

    def C(sgn, kps):
        """y/G for arm ij (sgn=+1, start sat i) or ji (sgn=-1, start sat j): x|a| D
        exp(-i x k.p) exp(i x (1 - k.a)/2) sinc(x (1 + k.a)/2), phases in one cis."""
        w = x * (1 + sgn * ka) / 2                              # jnp.sinc(w / pi)
        w1 = jnp.where(w == 0, 1.0, w)
        sinc = jnp.where(w == 0, 1.0, jnp.sin(w1) / w1)
        return (x * alen * sinc) * cis(x * (0.5 * (1 - sgn * ka) - alen - kps))

    rp = lambda a_: jnp.roll(a_, 1, axis=-1)                    # a_i -> a_{i-1}
    Cp, Cm = C(1.0, kp), C(-1.0, jnp.roll(kp, -1, axis=-1))     # (N, 3) each

    mu = x * (2 * jnp.sqrt(alen))                               # sin_factors quirk: sqrt(|a|)
    sig = rp(jax.lax.complex(1 - jnp.cos(mu), jnp.sin(mu)))     # 2i sin(m) e^{-im}, m = mu/2; s_{i-1}

    def aet(g):
        yp, ym = Cp * g, Cm * g
        X = sig * (yp + D * ym - rp(ym) - rp(D) * rp(yp))       # (N, 3): X, Y, Z
        A = (X[:, 2] - X[:, 0]) / jnp.sqrt(2)
        E = (X[:, 0] - 2 * X[:, 1] + X[:, 2]) / jnp.sqrt(6)
        return jnp.stack([A, E], -1)

    return aet(0.5 * (au * au - av * av)), aet(au * av)


def templates_fast(params, f, lc):
    """Same as rb.templates(params, f, lisa): (P, X) = (T+ h22, Tx h22) * keep, (len(f), 2)."""
    p = jnp.asarray(params)
    pk = p.at[2].set(0.0).at[3].set(1.0).at[4].set(0.0).at[10].set(0.0)
    h22, _, keep, t_vec = resp._waveform_pols(pk, f, "D")       # t_vec/keep depend on Mc, tc only
    tp, tx = transfer_pc(lc, p[6], p[7], t_vec / YEAR, f)
    h = (h22 * keep)[:, None]
    return tp * h, tx * h


def make_templates_fn(lisa):
    """[pipeline hook] (params11, f) -> (P, X) with the fast transfer (rb.make_rb_pieces templates_fn)."""
    lc = lisa_consts(lisa)
    return lambda p, f: templates_fast(p, f, lc)


def _k_msun():
    from mbhb_ns.constants import MSUN
    from mbhb_ns.utils import _FREQ_TIME_CONST_INV
    return float(_FREQ_TIME_CONST_INV * MSUN ** (-5 / 3))


K_MSUN = _k_msun()       # t(f) = t_c - K_MSUN Mc[Msun]^(-5/3) f^(-8/3): no SI-mass powers (float32 overflow)


def h22_t_keep(p, f):
    """[rung 02] float32-safe (2,2) kernel (dL = 1 Mpc, iota = phic = psi = 0), Newtonian t(f) and
    merger keep-mask; = resp._waveform_pols(...)[0, 3, 2] (checked in aux/f32_check.py)."""
    from mbhb_ns.constants import BUFFER_SEC
    from mbhb_ns.waveforms import waveform_d
    mc = 10.0 ** p[0]
    one, zero = jnp.ones((), p.dtype), jnp.zeros((), p.dtype)
    hp, _ = waveform_d(jnp.stack([mc, p[1], p[8], p[9], one, p[5], zero, zero]), f)
    t = p[5] - K_MSUN * mc ** (-5.0 / 3.0) * f ** (-8.0 / 3.0)
    return hp, t, (t <= p[5] - BUFFER_SEC).astype(f.dtype)


def templates_rel(params, f, lc, t_ref):
    """[rung 02] float32-safe templates: params[5] is t_c RELATIVE to t_ref (s). The waveform's
    linear-in-t_c phase then carries only the relative time; the orbit is evaluated at
    t_ref/YEAR + t_rel(f)/YEAR (a Python-float constant plus a small term). Equals
    templates_fast(params with absolute t_c) up to the common factor exp(-2 pi i f t_ref)
    (checked in aux/f32_check.py), which cancels in relative-binning ratios."""
    p = jnp.asarray(params)
    h22, t_rel, keep = h22_t_keep(p, f)
    tp, tx = transfer_pc(lc, p[6], p[7], t_ref / YEAR + t_rel / YEAR, f)
    h = (h22 * keep)[:, None]
    return tp * h, tx * h
