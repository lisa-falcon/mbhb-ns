"""Physical constants and default frequency-grid settings.

Pure Python/float constants -- no jax or physics-package dependency, so this module
is trivially importable and testable on its own.
"""

C_LIGHT = 299792458.0  # m/s
G_NEWTON = 6.674e-11  # m^3 kg^-1 s^-2
MSUN = 1.989e30  # kg
MPC = 3.086e22  # m
GMSUN = MSUN * G_NEWTON / C_LIGHT**2
GMSUN_HZ = MSUN * G_NEWTON / C_LIGHT**3
DAY = 24 * 3600
YEAR = 365.25 * DAY

# Bottom of the LISA sensitivity band used for the default frequency grid.
FMIN = 3e-5

# Waveform phase reference frequency (Hz). The LDC manual (sec 6.2.1) anchors
# the MBHB phase at 3 mHz; using the same fixed anchor makes phic
# grid-independent and directly comparable to LDC conventions (up to a fixed
# constant offset between ripple's and the LDC generator's phase-at-reference
# definitions -- measured against the LDC1-1 data, see configs/ldc1_1.yaml).
F_REF = 3.0e-3

# Default frequency-grid spacing (Hz), ~1-day resolution. Empirically checked in the
# reference repo against a much finer grid: reproduces the SNR exactly and Fisher
# parameter uncertainties to ~2%, with ~10x fewer points than the 1e-6 Hz finest bin
# BakerMarsat-LDC1-1 report using.
DF = 1e-5

# How close to merger (in seconds) t(f) is allowed to get before being cut off; sets
# the default grid's fmax. Empirically where results stop changing as fmax grows.
BUFFER_SEC = 3.0

# Start of the observation window, same epoch tc is measured from (t=0). Clamps the
# grid's fmin so it never implies GW cycles from before data collection began
# (LDC-manual-002.pdf section 3.1, Radler: 41943040 s starting at t=0).
T_OBS_START = 0.0
