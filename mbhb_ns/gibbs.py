"""Block-Gibbs constrained-slice nested sampling (SwiG structure).

Direct port of the validated kernel in lisa_gwb_ewd (gwb_lisa/gibbs.py) --
outer Gibbs sweep over parameter blocks, inner hit-and-run slice sampling per
block with per-block covariances adapted from the live points, wrapped in the
blackjax fork's adaptive-NS machinery. Three adaptations for mbhb_ns:

  1. blocks are lists of parameter NAMES (of the sampled subset), resolved to
     local indices by the driver;
  2. periodic wrapping is generalized from [0, period) to arbitrary prior
     boxes: a periodic parameter with box (lo, hi) wraps as
     (x - lo) mod (hi - lo) + lo  (lambda, psi, phic boxes each span exactly
     one period of the likelihood);
  3. positions are flat arrays over the sampled subset (not unit-cube), with
     a uniform box log-prior.

The likelihood cache (fast/slow) integration comes in a later step: this
kernel calls a single ``loglikelihood_fn(u)``; pairing slow blocks with
cache regeneration and fast blocks with eval_fast is the SwiG completion on
top of this structure (modular-jim sampler/fastslow.py pattern).
"""

from functools import partial
from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp

import blackjax
from blackjax.mcmc.ss import sample_direction_from_covariance
from blackjax.ns.adaptive import build_kernel as build_adaptive_kernel
from blackjax.ns.adaptive import init as adaptive_init
from blackjax.ns.base import delete_fn as default_delete_fn
from blackjax.ns.from_mcmc import update_with_mcmc_take_last


class GibbsState(NamedTuple):
    position: jax.Array
    logdensity: jax.Array
    loglikelihood: jax.Array
    loglikelihood_birth: jax.Array


# ---------------------------------------------------------------------------
# exact likelihood-evaluation accounting (opt-in via build_kernel
# count_evals=True). The slice while-loops already carry their iteration
# counts; each iteration performs exactly one loglikelihood evaluation, so
# the counter is exact. Counts are flushed once per walker per kernel step
# through jax.debug.callback into this process-level accumulator --
# negligible overhead relative to the likelihood itself.
# ---------------------------------------------------------------------------

EVAL_COUNTER = {"loglike": 0, "waveform": 0}
# NOTE: with the current (non-SwiG) wiring every loglikelihood call
# regenerates the waveform cache, so waveform == loglike; kept as
# separate keys so the accounting stays honest if fast-block cache
# reuse is ever wired into the kernel.


def reset_eval_counter():
    EVAL_COUNTER["loglike"] = 0
    EVAL_COUNTER["waveform"] = 0


def read_eval_counter():
    return dict(EVAL_COUNTER)


def _accumulate_evals(n):
    EVAL_COUNTER["loglike"] += int(n)
    EVAL_COUNTER["waveform"] += int(n)


def _regularize_cov(cov, eps=1e-6):
    return cov + eps * jnp.eye(cov.shape[0])


def _make_block_stepper(block_indices, periodic_boxes):
    """f(arr, d, t) -> arr + t d, wrapping periodic entries into their box.

    periodic_boxes maps a LOCAL (within-subset) parameter index to (lo, hi);
    the parameter wraps modulo the box width.
    """
    wrap = [(local_i, periodic_boxes[g]) for local_i, g in enumerate(block_indices)
            if g in periodic_boxes]
    if not wrap:
        return lambda arr, d, t: arr + t * d

    def stepper(arr, d, t):
        new = arr + t * d
        for local_i, (lo, hi) in wrap:
            new = new.at[local_i].set((new[local_i] - lo) % (hi - lo) + lo)
        return new

    return stepper


def init_gibbs_state(position, logprior_fn, loglikelihood_fn,
                     loglikelihood_birth=jnp.nan):
    logprior = logprior_fn(position)
    logL = loglikelihood_fn(position)
    return GibbsState(position=position, logdensity=logprior,
                      loglikelihood=logL,
                      loglikelihood_birth=jnp.array(loglikelihood_birth)
                      * jnp.ones_like(logL))


def update_gibbs_kernel_params(rng_key, state, info, inner_kernel_params=None,
                               *, blocks, diagonal_blocks=None,
                               block_transforms=None):
    positions = state.particles.position
    if diagonal_blocks is None:
        diagonal_blocks = [False] * len(blocks)
    if block_transforms is None:
        block_transforms = [None] * len(blocks)
    cov_list = []
    for blk, diag, tf in zip(blocks, diagonal_blocks, block_transforms):
        block = positions[:, jnp.array(blk)]
        if tf is not None:
            block = jax.vmap(tf[0])(block)
        cov = jnp.atleast_2d(jnp.cov(block, rowvar=False, ddof=0))
        if diag:
            cov = jnp.diag(jnp.diag(cov))
        cov_list.append(_regularize_cov(cov))
    return {"cov_list": cov_list}


def build_kernel(logprior_fn, loglikelihood_fn, blocks, n_dims, *,
                 num_inner_steps=None, num_gibbs_sweeps=1, num_delete=1,
                 max_steps=10, max_shrinkage=100, periodic_boxes=None,
                 diagonal_blocks=None, block_transforms=None,
                 involution=None, count_evals=False):
    """The adaptive block-Gibbs NS kernel (see lisa_gwb_ewd gibbs.build_kernel
    for the reference parameter documentation).

    block_transforms: optional list (parallel to blocks) of None or
    (forward, inverse) callables on the block subvector. Slice directions,
    covariances, and line moves happen in the TRANSFORMED coordinates;
    positions stay physical everywhere else (prior/likelihood/storage).
    Transforms MUST be volume-preserving (|Jacobian| = 1, e.g. triangular
    shear maps) -- there is no density correction -- and cannot be combined
    with periodic entries in the same block.

    involution: optional callable position -> position (or
    position -> (position, log|det DT|)) implementing an involution
    (T(T(u)) = u), applied once per kernel invocation as a Metropolis
    move targeting the prior restricted to logL > L*: accept iff the
    image satisfies the likelihood constraint and
    log U < logprior(T u) - logprior(u) + log|det DT(u)|. A bare-position
    return implies a volume-preserving map (|det DT| = 1). Use for known
    discrete posterior degeneracies (e.g. the sky-reflection mode pair) --
    it gives the sampler direct inter-mode transport that slice steps
    cannot provide, without biasing the target.
    """
    if num_inner_steps is None:
        num_inner_steps = n_dims
    periodic_boxes = periodic_boxes or {}
    if block_transforms is None:
        block_transforms = [None] * len(blocks)
    for blk, tf in zip(blocks, block_transforms):
        if tf is not None and any(g in periodic_boxes for g in blk):
            raise ValueError("block_transforms cannot be combined with "
                             "periodic parameters in the same block")

    block_idx_arrays = [jnp.array(blk, dtype=jnp.int32) for blk in blocks]
    block_steppers = [_make_block_stepper(blk, periodic_boxes) for blk in blocks]
    steps_per_block = [max(1, num_inner_steps * len(blk) // n_dims)
                       for blk in blocks]

    def _make_block_slice(idx_arr, stepper, transform):
        fwd = (lambda b: b) if transform is None else transform[0]
        inv = (lambda b: b) if transform is None else transform[1]

        def _slice(rng_key, block_arr, d_dir, pos, cur_logL, cur_logprior,
                   loglikelihood_0):
            u_key, expand_key, shrink_key = jax.random.split(rng_key, 3)
            log_slice = cur_logprior + jnp.log(jax.random.uniform(u_key))
            block_t = fwd(block_arr)

            def _eval_at_t(t):
                new_arr = inv(stepper(block_t, d_dir, t))
                new_pos = pos.at[idx_arr].set(new_arr)
                new_logprior = logprior_fn(new_pos)
                new_logL = loglikelihood_fn(new_pos)
                in_slice = new_logprior >= log_slice
                in_contour = new_logL > loglikelihood_0
                is_valid = jnp.isfinite(new_logprior) & in_slice & in_contour
                return new_arr, new_logprior, new_logL, is_valid

            u_init, v_init = jax.random.uniform(expand_key, (2,))
            j = jnp.floor(max_steps * v_init).astype(jnp.int32)
            k = (max_steps - 1) - j

            def _expand(carry):
                i, s, t, _ = carry
                t = t + s
                _, _, _, is_valid = _eval_at_t(t)
                return i - 1, s, t, is_valid

            def _expand_cond(carry):
                i, _, _, is_valid = carry
                return is_valid & (i > 0)

            i_left, _, left, _ = jax.lax.while_loop(
                _expand_cond, _expand, (j + 1, -1.0, 1.0 - u_init, True))
            i_right, _, right, _ = jax.lax.while_loop(
                _expand_cond, _expand, (k + 1, 1.0, -u_init, True))

            def _shrink(carry):
                n, rng_key, left, right, arr, lp, ll_val, accepted = carry
                rng_key, subkey = jax.random.split(rng_key)
                t = jax.random.uniform(subkey, minval=left, maxval=right)
                new_arr, new_lp, new_ll, is_valid = _eval_at_t(t)
                left = jnp.where(t < 0, t, left)
                right = jnp.where(t > 0, t, right)
                return (n + 1, rng_key, left, right, new_arr, new_lp, new_ll,
                        is_valid)

            def _shrink_cond(carry):
                n, *_, accepted = carry
                return ~accepted & (n < max_shrinkage)

            n_shrink, _, _, _, final_arr, _, final_ll, accepted = \
                jax.lax.while_loop(
                    _shrink_cond, _shrink,
                    (0, shrink_key, left, right, block_arr, cur_logprior,
                     cur_logL, False))

            out_arr = jnp.where(accepted, final_arr, block_arr)
            out_logL = jnp.where(accepted, final_ll, cur_logL)
            # exact likelihood-eval count: one eval per expansion step
            # (initial budgets j+1 / k+1 count down) + one per shrink step
            n_evals = (j + 1 - i_left) + (k + 1 - i_right) + n_shrink
            return pos.at[idx_arr].set(out_arr), out_logL, n_evals

        return _slice

    block_slice_fns = [_make_block_slice(block_idx_arrays[i], block_steppers[i],
                                         block_transforms[i])
                       for i in range(len(blocks))]
    block_fwd_fns = [(lambda b: b) if tf is None else tf[0]
                     for tf in block_transforms]

    def constrained_mcmc_gibbs_fn(rng_key, state, loglikelihood_0, cov_list):
        position = state.position
        cur_logL = state.loglikelihood
        total_evals = jnp.asarray(0, dtype=jnp.int32)

        if involution is not None:
            rng_key, inv_key = jax.random.split(rng_key)
            out = involution(position)
            # the involution may return (position, log|det DT|) for maps
            # that are not volume-preserving in the sampled coordinates
            # (e.g. sky reflections in (lambda, beta)); a bare position
            # implies |det DT| = 1
            pos2, ljac = out if isinstance(out, tuple) else (out, 0.0)
            logl2 = loglikelihood_fn(pos2)
            dlp = logprior_fn(pos2) - logprior_fn(position)
            accept = (logl2 > loglikelihood_0) & \
                (jnp.log(jax.random.uniform(inv_key)) < dlp + ljac)
            position = jnp.where(accept, pos2, position)
            cur_logL = jnp.where(accept, logl2, cur_logL)
            total_evals = total_evals + 1

        for block_idx in range(len(blocks)):
            slice_fn = block_slice_fns[block_idx]
            idx_arr = block_idx_arrays[block_idx]
            block_cov = cov_list[block_idx]
            n_steps = steps_per_block[block_idx]
            fwd = block_fwd_fns[block_idx]

            def _make_scan_step(step_fn, idx_arr, bcov, fwd):
                def scan_step(carry, rng_key):
                    pos, cur_logL = carry
                    rng_key, dir_key = jax.random.split(rng_key)
                    block_arr = pos[idx_arr]
                    # direction lives in the transformed coordinates (as does
                    # the covariance it is drawn from)
                    d_dir = sample_direction_from_covariance(
                        dir_key, fwd(block_arr), bcov)
                    cur_logprior = logprior_fn(pos)
                    new_pos, new_logL, n_evals = step_fn(
                        rng_key, block_arr, d_dir, pos, cur_logL, cur_logprior,
                        loglikelihood_0)
                    return (new_pos, new_logL), n_evals

                return scan_step

            scan_step = _make_scan_step(slice_fn, idx_arr, block_cov, fwd)
            block_keys = jax.random.split(rng_key, n_steps + 1)
            rng_key = block_keys[0]
            (position, cur_logL), step_evals = jax.lax.scan(
                scan_step, (position, cur_logL), block_keys[1:])
            total_evals = total_evals + jnp.sum(step_evals)

        if count_evals:
            jax.debug.callback(_accumulate_evals, total_evals)
        final_state = GibbsState(
            position=position, logdensity=logprior_fn(position),
            loglikelihood=cur_logL,
            loglikelihood_birth=jnp.array(loglikelihood_0))
        return final_state, (None, None)

    inner_kernel = update_with_mcmc_take_last(
        constrained_mcmc_gibbs_fn, num_mcmc_steps=num_gibbs_sweeps,
        num_delete=num_delete)
    delete_fn_partial = partial(default_delete_fn, num_delete=num_delete)
    _update_params = partial(update_gibbs_kernel_params, blocks=blocks,
                             diagonal_blocks=diagonal_blocks,
                             block_transforms=block_transforms)
    return build_adaptive_kernel(delete_fn_partial, inner_kernel,
                                 update_inner_kernel_params_fn=_update_params)


def as_top_level_api(logprior_fn, loglikelihood_fn, blocks, n_dims, *,
                     num_inner_steps=None, num_gibbs_sweeps=1, num_delete=1,
                     max_steps=10, max_shrinkage=100, periodic_boxes=None,
                     diagonal_blocks=None, block_transforms=None,
                     involution=None, init_chunk=None, count_evals=False):
    """Block-Gibbs NS SamplingAlgorithm(init, step) over flat positions.

    init_chunk: evaluate the initial live points' likelihoods in chunks of
    this size instead of one vmap over all of them -- needed when
    n_live x per-eval memory exceeds the device (e.g. large-n_bins
    heterodyned likelihoods with n_live >~ 10^4).
    """
    kernel = build_kernel(
        logprior_fn, loglikelihood_fn, blocks, n_dims,
        num_inner_steps=num_inner_steps, num_gibbs_sweeps=num_gibbs_sweeps,
        num_delete=num_delete, max_steps=max_steps,
        max_shrinkage=max_shrinkage, periodic_boxes=periodic_boxes,
        diagonal_blocks=diagonal_blocks, block_transforms=block_transforms,
        involution=involution, count_evals=count_evals)

    def init_fn(position, rng_key=None):
        update_params = partial(update_gibbs_kernel_params, blocks=blocks,
                                diagonal_blocks=diagonal_blocks,
                                block_transforms=block_transforms)
        vmapped = jax.vmap(
            lambda p: init_gibbs_state(p, logprior_fn, loglikelihood_fn))
        if init_chunk is None:
            init_state_fn = vmapped
        else:
            def init_state_fn(ps):
                outs = [vmapped(ps[i:i + init_chunk])
                        for i in range(0, ps.shape[0], init_chunk)]
                return jax.tree.map(
                    lambda *xs: jnp.concatenate(xs, axis=0), *outs)
        return adaptive_init(
            position,
            init_state_fn=init_state_fn,
            update_inner_kernel_params_fn=update_params,
            rng_key=rng_key)

    def step_fn(rng_key, state):
        return kernel(rng_key, state)

    return blackjax.base.SamplingAlgorithm(init_fn, step_fn)
