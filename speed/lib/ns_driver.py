"""Block-Gibbs NS driver in a chart u with an explicit log-determinant.

Copied from validation/36_reparam.py::run_reparam_gibbs (commit 27728da); changes
tagged [mbhb-speed]: the autodiff slogdet is replaced by the chart's closed-form
`logdet` (tests: aux/coordcheck.py), and provenance is recorded.
"""
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.ns import utils as ns_utils

from mbhb_ns import gibbs, sampler
from mbhb_ns.params import PARAM_NAMES_11


def provenance():
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    return dict(
        commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root).stdout.strip(),
        dirty=bool(subprocess.run(["git", "status", "--porcelain", "speed", "mbhb_ns"], capture_output=True,
                                  text=True, cwd=root).stdout.strip()),
        jax=jax.__version__, devices=str(jax.devices()), date=time.strftime("%Y-%m-%d %H:%M:%S"))


def run(rng_key, loglike_full, phys_names, base_params, chart, box, blocks,
        periodic_u, *, n_live=1000, n_delete=None, num_inner_steps=None,
        involution=None, n_posterior=4000, logZ_tol=0.5, max_iter=100000,
        verbose=False):
    fwd, inv, u_names, logdet = chart[:4]
    init = chart[4] if len(chart) > 4 else None   # [mbhb-speed] dummy-dim charts
    ndim = len(phys_names)
    ndim_u = len(u_names)
    assert sorted(sum(blocks, [])) == sorted(u_names)
    n_delete = n_delete if n_delete is not None else max(1, n_live // 10)
    num_inner_steps = num_inner_steps or 2 * len(u_names)
    los = jnp.asarray([box[n][0] for n in phys_names])
    his = jnp.asarray([box[n][1] for n in phys_names])
    log_volume = float(jnp.sum(jnp.log(his - los)))
    idx_full = jnp.asarray([PARAM_NAMES_11.index(n) for n in phys_names])
    base = jnp.asarray(base_params)
    local = {n: i for i, n in enumerate(u_names)}
    block_idx = [[local[n] for n in blk] for blk in blocks]
    periodic_boxes = {local[n]: b for n, b in periodic_u.items()}

    def logprior_fn(u):
        x = inv(u)
        inside = jnp.all((x >= los) & (x <= his)) & jnp.all(jnp.isfinite(u))
        return jnp.where(inside, -log_volume + logdet(u), -jnp.inf)  # [mbhb-speed]

    def loglikelihood_fn(u):
        return loglike_full(base.at[idx_full].set(inv(u)))

    rng_key, prior_key = jax.random.split(rng_key)
    x0 = jax.random.uniform(prior_key, (n_live, ndim)) * (his - los) + los
    if init is None:
        particles = jax.vmap(fwd)(x0)
    else:
        rng_key, rk = jax.random.split(rng_key)
        particles = jax.vmap(init)(jax.random.split(rk, n_live), x0)
    ns = gibbs.as_top_level_api(
        logprior_fn, loglikelihood_fn, block_idx, ndim_u,
        num_inner_steps=num_inner_steps, num_gibbs_sweeps=1,
        num_delete=n_delete, periodic_boxes=periodic_boxes,
        involution=involution)
    final_info, info = sampler.run_algorithm(rng_key, ns, particles, max_iter=max_iter,
                                             logZ_tol=logZ_tol, verbose=verbose)
    rng_key, sample_key, ess_key = jax.random.split(rng_key, 3)
    flat_u = ns_utils.sample(sample_key, final_info, shape=n_posterior).position
    flat_x = jax.vmap(inv)(flat_u)
    info.update(
        samples={n: np.asarray(flat_x[:, i]) for i, n in enumerate(phys_names)},
        u_samples={n: np.asarray(flat_u[:, i]) for i, n in enumerate(u_names)},
        ess=float(ns_utils.ess(ess_key, final_info)),
        sampled_names=list(phys_names), u_names=list(u_names), blocks=blocks,
        final_info=final_info)
    return info


def run_u(rng_key, logprior_fn, loglikelihood_fn, init_fn, to_phys, u_names, phys_names,
          blocks, periodic_u, *, n_live=1000, n_delete=None, num_inner_steps=None,
          involution=None, n_posterior=4000, logZ_tol=0.5, max_iter=100000, verbose=False):
    """[mbhb-speed] block-Gibbs NS on a chart given directly by its (data-free)
    logprior in u, loglikelihood in u and a prior sampler init_fn(key, n)."""
    ndim_u = len(u_names)
    n_delete = n_delete if n_delete is not None else max(1, n_live // 10)
    num_inner_steps = num_inner_steps or 2 * ndim_u
    local = {n: i for i, n in enumerate(u_names)}
    block_idx = [[local[n] for n in blk] for blk in blocks]
    periodic_boxes = {local[n]: b for n, b in periodic_u.items()}
    rng_key, k0 = jax.random.split(rng_key)
    particles = init_fn(k0, n_live)
    ns = gibbs.as_top_level_api(logprior_fn, loglikelihood_fn, block_idx, ndim_u,
                                num_inner_steps=num_inner_steps, num_gibbs_sweeps=1,
                                num_delete=n_delete, periodic_boxes=periodic_boxes,
                                involution=involution)
    final_info, info = sampler.run_algorithm(rng_key, ns, particles, max_iter=max_iter,
                                             logZ_tol=logZ_tol, verbose=verbose)
    rng_key, sample_key, ess_key = jax.random.split(rng_key, 3)
    flat_u = ns_utils.sample(sample_key, final_info, shape=n_posterior).position
    flat_x = jax.jit(jax.vmap(to_phys))(flat_u)
    info.update(
        samples={n: np.asarray(flat_x[:, PARAM_NAMES_11.index(n)]) for n in phys_names},
        u_samples={n: np.asarray(flat_u[:, i]) for i, n in enumerate(u_names)},
        ess=float(ns_utils.ess(ess_key, final_info)), final_info=final_info)
    return info
