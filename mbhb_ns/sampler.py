"""Minimal nested-sampling driver for subspace runs (plumbing tier).

Run-loop pattern follows the validated drivers in the reference codebases
(lisa_gwb_ewd gwb_lisa/gibbs.py run_gibbs_nss and modular-jim's baseline NSS
driver): jitted step with a timed JIT warmup, dead-point accumulation in a
Python list, termination when logZ_live - logZ < -logZ_tol (checked every 10
iterations), ns_utils.finalise, and evidence from simulated log-weights.

The inner kernel here is the fork's plain NSS (global hit-and-run slice with
covariance-adapted directions) -- appropriate for the low-dimensional
plumbing runs this module is for. The SwiG fast/slow block kernel is a later
stage. NOTE: the plain stepper has no periodic wrapping; keep periodic
parameters (phic, lambda, psi) either fixed or well away from their bound
edges in these runs.

Particles are dicts {param_name: value}, per the fork's ns_utils.uniform_prior;
subspace runs embed the sampled parameters into the full 11-vector with the
rest held at `base_params`.
"""

import time

import jax
import jax.numpy as jnp
from blackjax.ns import utils as ns_utils
from blackjax.ns.nss import as_top_level_api as nss_api
from jax.scipy.special import logsumexp

from .params import LDC1_1_PRIOR_BOUNDS, PARAM_NAMES_11


def evidence(rng_key, final_info, n_weight_samples=200):
    """(logZ, logZ_err) from a finalised NSInfo (reference implementation)."""
    logw = ns_utils.log_weights(rng_key, final_info, shape=n_weight_samples)
    logz = float(logsumexp(logw.mean(axis=-1)))
    logz_err = float(jnp.std(logsumexp(logw, axis=0)))
    return logz, logz_err


def run_algorithm(rng_key, ns, initial_particles, *, max_iter=100000,
                  logZ_tol=0.5, verbose=False):
    """Run any (init, step) NS SamplingAlgorithm to termination (shared loop
    for the plain-NSS and block-Gibbs kernels).

    Returns (final_info, info_dict) exactly like the reference drivers:
    final_info is the finalised NSInfo (dead + live points); info_dict has
    logZ, logZ_err, n_iter, jit_time_s, sample_time_s.
    """
    rng_key, init_key = jax.random.split(rng_key)
    state = ns.init(initial_particles, rng_key=init_key)
    jit_step = jax.jit(ns.step)

    rng_key, step_key = jax.random.split(rng_key)
    t0 = time.time()
    state, info = jit_step(step_key, state)
    jax.block_until_ready(state.particles.loglikelihood)
    t_jit = time.time() - t0
    dead_points = [info]
    if verbose:
        print(f"  NSS JIT warmup: {t_jit:.1f}s", flush=True)

    t0 = time.time()
    i = 1
    for i in range(1, max_iter):
        rng_key, step_key = jax.random.split(rng_key)
        state, info = jit_step(step_key, state)
        dead_points.append(info)

        if i % 10 == 0:
            logz_live = float(state.integrator.logZ_live)
            logz_dead = float(state.integrator.logZ)
            if verbose and i % 50 == 0:
                print(f"  NSS iter {i}: logZ={logz_dead:.2f}, "
                      f"logZ_live={logz_live:.2f}", flush=True)
            if (logz_live - logz_dead) < -logZ_tol:
                break

    jax.block_until_ready(state.particles.loglikelihood)
    t_sample = time.time() - t0

    final_info = ns_utils.finalise(state, dead_points, update_info=False)
    rng_key, weight_key = jax.random.split(rng_key)
    logz, logz_err = evidence(weight_key, final_info)
    return final_info, {
        "logZ": logz, "logZ_err": logz_err, "n_iter": i + 1,
        "jit_time_s": t_jit, "sample_time_s": t_sample,
    }


def run_nss(rng_key, logprior_fn, loglikelihood_fn, initial_particles, *,
            num_inner_steps, n_delete, max_iter=100000, logZ_tol=0.5,
            verbose=False):
    """Run the fork's plain NSS to termination (dict particles)."""
    ns = nss_api(logprior_fn, loglikelihood_fn,
                 num_inner_steps=num_inner_steps, num_delete=n_delete)
    return run_algorithm(rng_key, ns, initial_particles, max_iter=max_iter,
                         logZ_tol=logZ_tol, verbose=verbose)


def run_subspace(rng_key, loglike_full, sampled_names, base_params, *,
                 bounds=None, n_live=500, n_delete=None, num_inner_steps=None,
                 n_posterior=2000, logZ_tol=0.5, max_iter=100000,
                 verbose=False):
    """Nested-sample a SUBSET of the 11 parameters, others fixed at base_params.

    loglike_full: logL(full 11-vector) (e.g. from likelihood.make_likelihood)
    sampled_names: parameter names to sample
    bounds: {name: (lo, hi)} uniform prior box; defaults to the BakerMarsat
            comparison-document bounds (params.LDC1_1_PRIOR_BOUNDS)

    Returns dict with posterior 'samples' ({name: array}), 'logZ', 'logZ_err',
    'final_info', and run statistics.
    """
    ndim = len(sampled_names)
    n_delete = n_delete if n_delete is not None else max(1, n_live // 10)
    num_inner_steps = (num_inner_steps if num_inner_steps is not None
                       else 10 * ndim)
    box = {n: (bounds or LDC1_1_PRIOR_BOUNDS)[n] for n in sampled_names}
    idx = jnp.asarray([PARAM_NAMES_11.index(n) for n in sampled_names])
    base = jnp.asarray(base_params)

    rng_key, prior_key = jax.random.split(rng_key)
    particles, logprior_fn = ns_utils.uniform_prior(prior_key, n_live, box)

    def loglikelihood_fn(p):
        full = base.at[idx].set(jnp.stack([p[n] for n in sampled_names]))
        return loglike_full(full)

    final_info, info = run_nss(
        rng_key, logprior_fn, loglikelihood_fn, particles,
        num_inner_steps=num_inner_steps, n_delete=n_delete,
        max_iter=max_iter, logZ_tol=logZ_tol, verbose=verbose)

    rng_key, sample_key, ess_key = jax.random.split(rng_key, 3)
    # ns_utils.sample returns the resampled particle STATE; positions live in
    # .position (same as lisa_gwb_ewd's resample_nss). The result is an
    # EQUAL-WEIGHT posterior resample (multinomial in the importance
    # weights, with replacement): safe to histogram directly, but if
    # ess < n_posterior the draws contain duplicates -- check info['ess'].
    samples = ns_utils.sample(sample_key, final_info, shape=n_posterior).position
    info.update(final_info=final_info, samples=samples, bounds=box,
                ess=float(ns_utils.ess(ess_key, final_info)),
                sampled_names=list(sampled_names))
    return info


# periodic prior boxes (box spans exactly one period of the likelihood)
PERIODIC_NAMES = ("phic", "lambda", "psi")


def save_run(run, path, save_chain=False):
    """Persist the parts of a run needed by downstream analysis (samples,
    evidence, bounds).

    save_chain=True additionally stores the FULL nested-sampling record
    from final_info: every dead+live point's position, loglikelihood and
    loglikelihood_birth. Those three arrays determine the run completely
    -- the live set at contour L* is {logL_birth < L* <= logL} -- so the
    evolution of the live points over the run can be reconstructed
    exactly afterwards (see live_set_history). Costs a few MB; off by
    default because the older runs were saved without it."""
    import numpy as np

    names = run["sampled_names"]
    extra = {}
    if save_chain and run.get("final_info") is not None:
        p = run["final_info"].particles
        extra = dict(
            chain_position=np.asarray(p.position),
            chain_logl=np.asarray(p.loglikelihood),
            chain_logl_birth=np.asarray(p.loglikelihood_birth))
    np.savez_compressed(
        path, sampled_names=np.array(names),
        logZ=run["logZ"], logZ_err=run["logZ_err"], n_iter=run["n_iter"],
        sample_time_s=run.get("sample_time_s", np.nan),
        jit_time_s=run.get("jit_time_s", np.nan),
        ess=run.get("ess", np.nan),
        bounds_lo=np.array([run["bounds"][n][0] for n in names]),
        bounds_hi=np.array([run["bounds"][n][1] for n in names]),
        **extra,
        **{f"samples_{n}": np.asarray(run["samples"][n]) for n in names})


def live_set_history(chain, n_steps=200, n_live=None):
    """Reconstruct the live-point set as the run progressed.

    A nested sampling run is fully described by its dead points: the
    live set at likelihood contour L* is exactly
    {i : logL_birth[i] < L* <= logL[i]}. This walks L* up through the
    dead-point sequence and returns, at each step, the live set's index
    mask plus the standard nested-sampling clock.

    chain: dict with 'position' (N, D), 'logl' (N,), 'logl_birth' (N,).

    Returns dict with:
      logl_star (n_steps,)  likelihood contour of each snapshot
      logX      (n_steps,)  log prior volume, -(n_dead so far)/n_live
      n_live_at (n_steps,)  live-set size (constant except at the end)
      masks     (n_steps, N) bool, the live set at each snapshot
    """
    import numpy as np

    logl = np.asarray(chain["logl"])
    # the initial live points are born "before" any contour; the sampler
    # records that as NaN, so map it to -inf before comparing
    birth = np.nan_to_num(np.asarray(chain["logl_birth"]), nan=-np.inf)
    order = np.argsort(logl)
    if n_live is None:                      # = size of the initial set
        n_live = int(np.isneginf(birth).sum())
    steps = np.unique(np.linspace(0, len(order) - 1, n_steps).astype(int))
    logl_star = logl[order][steps]
    masks = (birth[None, :] < logl_star[:, None]) & \
            (logl[None, :] >= logl_star[:, None])
    return dict(logl_star=logl_star,
                logX=-(steps + 1) / float(n_live),
                n_live_at=masks.sum(axis=1),
                masks=masks)


def load_run(path):
    import numpy as np

    d = np.load(path, allow_pickle=False)
    names = [str(n) for n in d["sampled_names"]]
    return dict(
        sampled_names=names,
        samples={n: d[f"samples_{n}"] for n in names},
        logZ=float(d["logZ"]), logZ_err=float(d["logZ_err"]),
        n_iter=int(d["n_iter"]), sample_time_s=float(d["sample_time_s"]),
        ess=float(d["ess"]) if "ess" in d else float("nan"),
        jit_time_s=float(d["jit_time_s"]) if "jit_time_s" in d
        else float("nan"),
        bounds={n: (float(lo), float(hi)) for n, lo, hi
                in zip(names, d["bounds_lo"], d["bounds_hi"])},
        chain=({"position": d["chain_position"], "logl": d["chain_logl"],
                "logl_birth": d["chain_logl_birth"]}
               if "chain_position" in d.files else None))


def cached_run(path, rerun, run_factory, verbose=True,
               save_chain=False):
    """Load a saved run unless it is missing or rerun=True; else run + save.

    Standard pattern for the expensive sampling validations:
        run = cached_run(RUNS_DIR / "myrun.npz", args.rerun, lambda: run_...)
    """
    from pathlib import Path

    path = Path(path)
    if path.exists() and not rerun:
        if verbose:
            print(f"loading cached run {path.name} (use --rerun to resample)")
        return load_run(path)
    run = run_factory()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_run(run, path, save_chain=save_chain)
    if verbose:
        print(f"saved run to {path}")
    return run


def run_subspace_gibbs(rng_key, loglike_full, sampled_names, base_params,
                       blocks, *, bounds=None, n_live=500, n_delete=None,
                       num_inner_steps=None, num_gibbs_sweeps=1,
                       diagonal_blocks=None, block_transforms=None,
                       n_posterior=2000, logZ_tol=0.5,
                       max_iter=100000, verbose=False):
    """Block-Gibbs nested sampling of a SUBSET of the 11 parameters.

    blocks: list of blocks, each a list of parameter names drawn from
            sampled_names (must partition it), e.g.
            [["log10_Mc", "eta", "chi1", "chi2"], ["lambda", "beta"],
             ["log10_dL", "cos_iota", "psi"]]
    Periodic parameters (phic, lambda, psi) wrap inside their prior box
    automatically. Positions are flat arrays ordered as sampled_names.
    block_transforms: optional list parallel to blocks of None or
    (forward, inverse) volume-preserving maps on the block subvector --
    proposals happen in transformed coordinates (see gibbs.build_kernel).

    Returns the same dict as run_subspace.
    """
    from . import gibbs

    ndim = len(sampled_names)
    assert sorted(sum(blocks, [])) == sorted(sampled_names), \
        "blocks must partition sampled_names"
    n_delete = n_delete if n_delete is not None else max(1, n_live // 10)
    box = {n: (bounds or LDC1_1_PRIOR_BOUNDS)[n] for n in sampled_names}
    los = jnp.asarray([box[n][0] for n in sampled_names])
    his = jnp.asarray([box[n][1] for n in sampled_names])
    log_volume = jnp.sum(jnp.log(his - los))
    idx_full = jnp.asarray([PARAM_NAMES_11.index(n) for n in sampled_names])
    base = jnp.asarray(base_params)

    local = {n: i for i, n in enumerate(sampled_names)}
    block_idx = [[local[n] for n in blk] for blk in blocks]
    periodic_boxes = {local[n]: box[n] for n in sampled_names
                      if n in PERIODIC_NAMES}

    def logprior_fn(u):
        inside = jnp.all((u >= los) & (u <= his))
        return jnp.where(inside, -log_volume, -jnp.inf)

    def loglikelihood_fn(u):
        return loglike_full(base.at[idx_full].set(u))

    rng_key, prior_key = jax.random.split(rng_key)
    particles = jax.random.uniform(prior_key, (n_live, ndim)) * (his - los) + los

    ns = gibbs.as_top_level_api(
        logprior_fn, loglikelihood_fn, block_idx, ndim,
        num_inner_steps=num_inner_steps, num_gibbs_sweeps=num_gibbs_sweeps,
        num_delete=n_delete, periodic_boxes=periodic_boxes,
        diagonal_blocks=diagonal_blocks, block_transforms=block_transforms)

    final_info, info = run_algorithm(rng_key, ns, particles,
                                     max_iter=max_iter, logZ_tol=logZ_tol,
                                     verbose=verbose)

    rng_key, sample_key, ess_key = jax.random.split(rng_key, 3)
    # equal-weight importance resample (see run_subspace); duplicates if
    # ess < n_posterior
    flat = ns_utils.sample(sample_key, final_info, shape=n_posterior).position
    samples = {n: flat[:, local[n]] for n in sampled_names}
    info.update(final_info=final_info, samples=samples, bounds=box,
                ess=float(ns_utils.ess(ess_key, final_info)),
                sampled_names=list(sampled_names), blocks=blocks)
    return info
