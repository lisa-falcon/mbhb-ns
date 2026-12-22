"""Parameter naming, labeling, and prior-bound metadata for the 11-parameter model.

theta = [log10(Mc), eta, log10(dL), cos(iota), phic, tc, lambda, beta, chi1, chi2, psi]

Pure Python -- no jax/numpy dependency, so this module is trivially testable on its own.
"""

import math

# Index of tc within the 11-parameter injection vector.
TC_IDX = 5

PARAM_LABELS_11 = [
    "log10(Mc)", "eta", "log10(dL)", "cos(iota)", "phic",
    "tc", "lambda", "beta", "chi1", "chi2", "psi",
]

PARAM_NAMES_11 = [
    "log10_Mc", "eta", "log10_dL", "cos_iota", "phic",
    "tc", "lambda", "beta", "chi1", "chi2", "psi",
]

# Parameters whose bound box represents a period, not a hard physical limit: a sample
# landing just past one edge is the *same* configuration as one just past the other,
# not an invalid draw. Used by `posterior.draw_posterior_samples` to WRAP samples for
# these names back into [lo, hi) (mod the box width) instead of rejecting them --
# rejecting would throw away physically valid draws for no reason, and would bias the
# truncated distribution near the edges (see phic's case: the true value sits right at
# the edge of the wrong-convention box, where naive rejection would cut away roughly
# half of the real posterior mass).
PERIODIC_PARAM_NAMES = frozenset({"phic", "lambda", "psi"})

# Physical bounds for parameters that aren't simply "N sigma around the injection"
# (used by `inference.default_prior_bounds`/`inference.physical_prior_bounds`). Angles
# are given a full 2*pi/pi range rather than the injected value's own wrapped range,
# since phase-like parameters wrap around and a Fisher-sigma window around one point
# isn't meaningful for them.
#
# phic and psi both have period pi, not 2*pi, for this (2,2)-mode-only, non-precessing
# model -- NOT 2*pi as it might look from the raw parameter name. Verified directly,
# not just derived: `waveform_d(theta, freqs)` gives byte-identical hp at phic and
# phic+pi (and flips sign at phic+pi/2), confirming the period is pi. This falls out
# of the phase's `-2*phic` term (see ripplegw's `_gen_IMRPhenomD`): h0 ~ exp(i*2*phic),
# and exp(i*2*(phic+pi)) = exp(i*2*phic)*exp(2*pi*i) = exp(i*2*phic). psi's pi-period
# has the same origin (cos(2*psi)/sin(2*psi) are the only way it enters the response).
# A generic (-pi, pi) bound for phic (double its real period) would let rejection
# sampling accept values that are physically redundant with -- but numerically
# different from -- ones already covered, which is wrong for a "natural range" bound.
#
# Deliberately excludes log10_Mc, log10_dL, tc: unlike eta/cos_iota/angles/spins,
# there's no mass/distance/epoch range that's "physical" for *any* injection -- those
# three are specific to whatever system is in `config.yaml`, so they're sized purely
# from the Fisher sigma here. See `LDC1_1_PRIOR_BOUNDS` below for the actual bounds
# used to constrain the one specific system this repo's example injection matches.
PHYSICAL_PARAM_BOUNDS = {
    "eta": (1e-3, 0.25),
    "cos_iota": (-1.0, 1.0),
    "phic": (0.0, math.pi),
    "lambda": (-math.pi, math.pi),
    "beta": (-math.pi / 2, math.pi / 2),
    "chi1": (-0.999, 0.999),
    "chi2": (-0.999, 0.999),
    "psi": (0.0, math.pi),
}

# Exact prior box used by the BakerMarsat-LDC1-1_MBHB comparison run (see
# `examples/BakerMarsat-LDC1-1_MBHB/LDCsubmission_note.txt`), converted to this
# module's parametrization: Mc/dist -> log10; q -> eta via eta = q/(1+q)**2 (monotonic
# increasing for q in (0, 1], so the q bounds map directly to eta bounds); a1/a2 ->
# chi1/chi2 unchanged; tcL/lambL/betaL/psiL unchanged (lambL's [0, 2*pi) is the same
# box as [-pi, pi) up to the wrap-around convention already used here). Unlike
# `PHYSICAL_PARAM_BOUNDS`, these bounds are specific to that one injection (its mass
# range, distance range, and observation epoch) -- only meaningful when comparing
# against that specific LDC1-1 posterior, not a general-purpose default.
#
# phic here is (0, 2*pi) -- a full period wider than its real pi period (see
# PHYSICAL_PARAM_BOUNDS above) -- matching exactly what BakerMarsat's own sampler
# explored (readme: "phi from [0, 6.28319]"), i.e. a real 2*pi-wide prior on a
# pi-periodic quantity, sampling the same physical configuration twice. That's
# intentional on their end (common practice, not a bug), so this box matches their
# literal convention for the comparison overlay -- using (-pi, pi) here instead (an
# equally valid *wrap* of the same box in the abstract) would be wrong in practice:
# this injection's phic (~3.129, just under pi) sits right at the edge of (-pi, pi)
# but in the middle of (0, 2*pi), and naive box-edge rejection (rather than proper
# periodic wrapping -- see PERIODIC_PARAM_NAMES) would cut away roughly half the
# real posterior mass if the truth sits at an edge instead of the middle.
# True parameters of the LDC1-1 (Radler) MBHB injection, in this module's
# parametrization: FULL PRECISION from the LDC1-1_MBHB_v2 files' own
# GWSources truth (data/LDC1-1_MBHB_v2_*.hdf5; extraction + eqs (16)-(17)
# conversion in mbhb_ns.ldc, verified by validation 10). Kept in sync with
# configs/ldc1_1.yaml. The whole signal chain is validated against the
# noiseless v2 data at joint A+E match ~1 (validations 05-08); note the
# Fisher_LISA_MBHBs DEFAULT_INJECTION extrinsics are NOT this file's truth
# (distance 100.14 Gpc vs 56.006; psi 1.558 vs -0.2044).
LDC1_1_INJECTION = {
    "log10_Mc": 6.188639556163185,
    "eta": 0.2188453999206415,
    "log10_dL": 4.748232878491418,   # 56.00578366287752 Gpc (z = 5.7309)
    "cos_iota": 0.3393861153945584,  # iota = 1.224532 rad, eq (16) verbatim
    "phic": 0.723485,                # MODEL-frame: file PhaseAtCoalescence
                                     # (6.247897265570264) + 0.758773, the
                                     # fixed ripple-vs-LDC phase-anchor
                                     # offset at F_REF = 3 mHz (see
                                     # configs/ldc1_1.yaml)
    "tc": 24960000.0,
    "lambda": 3.5091,
    "beta": 0.29269632679489654,
    "chi1": 0.7534821857057837,
    "chi2": 0.6215875279643664,
    "psi": -0.2044459790071827,      # eq (17) verbatim
}


def injection_array(injection=None, wrapped=False):
    """Ordered 11-parameter array from an injection dict (default: LDC1-1 truth).

    wrapped=True wraps periodic parameters into the LDC1_1_PRIOR_BOUNDS boxes.
    NOTE (user-flagged gotcha): the raw truth lambda = 3.5091 lies OUTSIDE the
    (-pi, pi] prior box; it is only inside as its wrap -2.7741. Use
    wrapped=True whenever comparing truth against samples drawn in the box
    (the likelihood itself is periodic, so runs are unaffected either way).
    """
    injection = LDC1_1_INJECTION if injection is None else injection
    missing = [n for n in PARAM_NAMES_11 if n not in injection]
    if missing:
        raise ValueError(f"Injection missing parameters: {missing}")
    out = [float(injection[n]) for n in PARAM_NAMES_11]
    if wrapped:
        for n in PERIODIC_PARAM_NAMES:
            i = PARAM_NAMES_11.index(n)
            lo, hi = LDC1_1_PRIOR_BOUNDS[n]
            out[i] = (out[i] - lo) % (hi - lo) + lo
    return out


_LDC_MC_LO, _LDC_MC_HI = 14650.8, 1.46508e8  # Msun, LogDist
_LDC_Q_LO, _LDC_Q_HI = 0.0333333, 1.0  # LogDist
_LDC_DIST_LO, _LDC_DIST_HI = 186.687, 1.68018e7  # Mpc, LogDist
_eta_of_q = lambda q: q / (1 + q) ** 2

LDC1_1_PRIOR_BOUNDS = {
    "log10_Mc": (math.log10(_LDC_MC_LO), math.log10(_LDC_MC_HI)),
    "eta": (_eta_of_q(_LDC_Q_LO), _eta_of_q(_LDC_Q_HI)),
    "log10_dL": (math.log10(_LDC_DIST_LO), math.log10(_LDC_DIST_HI)),
    "cos_iota": (-1.0, 1.0),
    "phic": (0.0, 2 * math.pi),
    "tc": (2.396e7, 2.596e7),
    "lambda": (-math.pi, math.pi),
    "beta": (-math.pi / 2, math.pi / 2),
    "chi1": (-0.9, 1.0),
    "chi2": (-0.9, 1.0),
    "psi": (0.0, math.pi),
}
