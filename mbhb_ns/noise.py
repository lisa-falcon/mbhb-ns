"""LISA instrument noise: TM-acceleration + OMS, projected into TDI channels.

Everything is one-sided PSD in fractional-frequency units (the units the LDC
Radler TDI time series come in). The single-link spectra are the standard
analytic shapes

    S_acc(f) = A_tm^2 1e-30 [1+(4e-4/f)^2][1+(f/8e-3)^4] (2 pi f)^-4 (2 pi f/c)^2
    S_oms(f) = A_oms^2 1e-24 [1+(2e-3/f)^4] (2 pi f/c)^2

with A_tm in 1e-15 m s^-2 Hz^-1/2 (default 3) and A_oms in pm Hz^-1/2 (default
15), and the TDI projection (1.5-generation combinations) is done by
gw_response, keeping the full channel x channel covariance.

For equal arms the diagonal must reduce to the closed-form literature results
(e.g. the LDC manual), which is what tests/test_noise.py checks:

    S_X = 16 sin^2(x) [ 2(1 + cos^2 x) S_acc + S_oms ]
    S_A = S_E = 8 sin^2(x) [ 4(1 + cos x + cos^2 x) S_acc + (2 + cos x) S_oms ]
    S_T = 16 sin^2(x) sin^2(x/2) [ 8 sin^2(x/2) S_acc + S_oms ]

with x = 2 pi f L / c.
"""

import gw_response as gwr
import jax
import jax.numpy as jnp


def build_lisa():
    """The default LISA constellation (rigid analytic orbits, L = 2.5e9 m)."""
    return gwr.LISA()


def noise_psd_matrix(freqs, lisa=None, tdi_combination="AET",
                     tm_amp=3.0, oms_amp=15.0, time_in_years=0.0):
    """Full channel x channel one-sided noise PSD matrix, shape (N_f, 3, 3).

    `tm_amp` / `oms_amp` may be scalars (all six links identical) or length-6
    per-link vectors. The constellation geometry is evaluated at a single epoch
    `time_in_years`; for the rigid orbit model the arm lengths are constant, so
    the noise PSD is epoch-independent.

    The returned matrix is Hermitian at every frequency. For the AET
    combination it is numerically diagonal (equal-arm noise decorrelation);
    nothing downstream should rely on that, though -- use the full matrix.
    """
    lisa = lisa if lisa is not None else build_lisa()
    freqs = jnp.asarray(freqs)
    tm = jnp.broadcast_to(jnp.asarray(tm_amp, dtype=jnp.float64), (6,))
    oms = jnp.broadcast_to(jnp.asarray(oms_amp, dtype=jnp.float64), (6,))

    arms = lisa.detector_arms(time_in_years=time_in_years) / lisa.armlength
    x = lisa.x(freqs)
    tdi_idx = gwr.TDI_map[tdi_combination]

    tm_single = gwr.single_link_TM_acceleration_noise_variance(
        freqs, TM_acceleration_parameters=tm,
        arms_matrix_rescaled=arms, x_vector=x)
    oms_single = gwr.single_link_OMS_noise_variance(
        freqs, OMS_parameters=oms,
        arms_matrix_rescaled=arms, x_vector=x)

    psd = (gwr.tdi_projection(TDI_idx=tdi_idx, single_link_mat=tm_single,
                              arms_matrix_rescaled=arms, x_vector=x)
           + gwr.tdi_projection(TDI_idx=tdi_idx, single_link_mat=oms_single,
                                arms_matrix_rescaled=arms, x_vector=x))
    # drop the leading configuration (epoch) axis: (1, N_f, 3, 3) -> (N_f, 3, 3)
    return psd[0]


def noise_psd_diagonal(freqs, **kwargs):
    """Real one-sided PSDs of the (nominally uncorrelated) channels: (N_f, 3)."""
    return jnp.real(jnp.diagonal(noise_psd_matrix(freqs, **kwargs),
                                 axis1=-2, axis2=-1))


# --------------------------------------------------------------------------
# noise injection
# --------------------------------------------------------------------------

def _complex_standard_normal(key, shape):
    """z with E[z z^H] = I (Re and Im each N(0, 1/2))."""
    kr, ki = jax.random.split(key)
    return (jax.random.normal(kr, shape) + 1j * jax.random.normal(ki, shape)) / jnp.sqrt(2)


def draw_frequency_noise(key, freqs, df, psd=None, **psd_kwargs):
    """Frequency-domain Gaussian noise draw n(f_k), shape (N_f, 3) complex.

    Normalized for the Whittle likelihood with inner product
    (a|b) = 4 Re sum_k df a_k^H C_k^-1 b_k:  E[n_k n_k^H] = C(f_k) / (2 df),
    so that (n|n) ~ chi^2 with 2 N_f dof (E[(n|n)] = 2 N_f x N_channels / ...
    per channel 2 N_f), the standard continuum convention E[n(f) n(f')^H] =
    (1/2) C(f) delta(f-f') discretized with delta -> 1/df.

    Channel correlations are drawn faithfully via the Cholesky factor of the
    full channel x channel covariance (for AET the matrix is numerically
    diagonal, so this reduces to independent channels).

    `psd`: optionally pass a precomputed (N_f, 3, 3) matrix (e.g. to avoid
    recomputing per draw); otherwise built via noise_psd_matrix(freqs,
    **psd_kwargs).
    """
    psd = noise_psd_matrix(freqs, **psd_kwargs) if psd is None else psd
    # Hermitian PSD matrix; tiny imaginary dirt on the diagonal is removed so
    # cholesky is well posed
    herm = 0.5 * (psd + jnp.conj(jnp.swapaxes(psd, -1, -2)))
    chol = jnp.linalg.cholesky(herm)
    z = _complex_standard_normal(key, (len(jnp.atleast_1d(freqs)), 3))
    return jnp.einsum("fij,fj->fi", chol, z) / jnp.sqrt(2 * df)


def draw_time_noise(key, n_samples, dt, **psd_kwargs):
    """Real time-domain noise realization, shape (n_samples, 3).

    Generated in the frequency domain on the rfft grid with
    E[n_k n_k^H] = (N / (2 dt)) C(f_k) (the numpy rfft convention for
    one-sided PSDs) and inverse-transformed. DC and Nyquist bins are zeroed
    (the analytic PSD diverges at f=0 anyway; the likelihood never sees
    either).
    """
    freqs = jnp.fft.rfftfreq(n_samples, dt)
    interior = freqs[1:-1] if n_samples % 2 == 0 else freqs[1:]
    psd = noise_psd_matrix(interior, **psd_kwargs)
    herm = 0.5 * (psd + jnp.conj(jnp.swapaxes(psd, -1, -2)))
    chol = jnp.linalg.cholesky(herm)
    z = _complex_standard_normal(key, (len(interior), 3))
    coeffs = jnp.einsum("fij,fj->fi", chol, z) * jnp.sqrt(n_samples / (2 * dt))

    spectrum = jnp.zeros((len(freqs), 3), dtype=jnp.complex128)
    stop = len(freqs) - 1 if n_samples % 2 == 0 else len(freqs)
    spectrum = spectrum.at[1:stop].set(coeffs)
    return jnp.fft.irfft(spectrum, n=n_samples, axis=0)
