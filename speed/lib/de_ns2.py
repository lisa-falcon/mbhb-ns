"""Differential-evolution nested sampler as one lax.while_loop.

Copied from speed-limit results/ladder/phenomd_gw150914/05_de_sampler/run.py::make_de_nested_sampler
(speed-limit commit 9f373bbc), itself a re-implementation of NestDE (github.com/Mauropieroni/NestDE).
Changes tagged [mbhb-speed]:
  - [rung 11, de_ns2] log_density(c, aux): the event/fiducial arrays are an ARGUMENT of the compiled
    program (one compile per settings/dtype/shape, reused across stages and events);
  - an optional exact cube involution `swap` used as a move kind with probability p_swap
    (the LISA plane reflection); volume-preserving on the cube, so it is accepted iff the
    image stays above L* (uniform cube prior: no prior ratio);
  - initial_live draws in chunks (expensive likelihood).
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.scipy.special import logsumexp


def make_de_nested_sampler(log_density, ndim, n_live, n_batch, n_steps, dtype=jnp.float64, cr=0.9, jitter=1e-4,
                           log2_gamma=(-3.0, 1.0), p_jump=0.1, dlogz=0.1, max_iter=1000,
                           swap=None, p_swap=0.0, chunk=None, blocks=None):
    """blocks [mbhb-speed, D-double Gibbs]: optional int array (ndim,) of block ids. When given, every DE step moves
    only ONE block (all particles the same block; blocks alternate step by step from a random starting block per
    iteration: a Gibbs sweep inside each replacement walk); crossover, the forced coordinate and the DE scale gamma0
    are restricted to / tuned for that block. Swap (involution) moves still act on the full state."""
    N, K, d = n_live, n_batch, ndim
    H = (N - K) // 2
    gamma0 = float(2.38 / np.sqrt(2 * max(1.0, cr * d)))
    if blocks is not None:
        blocks = np.asarray(blocks, int); nblk = int(blocks.max()) + 1
        blk_onehot = jnp.asarray(blocks[None, :] == np.arange(nblk)[:, None])            # (nblk, d)
        gamma_blk = jnp.asarray([2.38 / np.sqrt(2 * max(1.0, cr * np.sum(blocks == b_))) for b_ in range(nblk)], dtype)
    if chunk is None:
        vlog_density = jax.vmap(log_density, in_axes=(0, None))
    else:      # [mbhb-speed X3] memory-heavy likelihoods (XHM: 10x10 Gram per bin): lax.map over chunks of vmaps
        vlog_density = lambda U, aux: lax.map(lambda c: log_density(c, aux), U, batch_size=chunk)
    n_alive = (N - jnp.arange(K)).astype(dtype)
    vswap = jax.vmap(swap) if swap is not None else None

    def de_moves(key, lstar, start, l_start, donor, aux):
        if blocks is not None:                     # (no extra split without blocks: unchanged random streams)
            key, k_off = random.split(key)
            off = random.randint(k_off, (), 0, nblk)

        def move(carry, ki):
            k, i = ki
            x, lx = carry
            ka, kb, kc, kf, kg, kj, ke, ks = random.split(k, 8)
            a = random.randint(ka, (K,), 0, H)
            b = (a + 1 + random.randint(kb, (K,), 0, H - 1)) % H
            if blocks is None:
                mask = (random.uniform(kc, (K, d), dtype) < cr) | (jnp.arange(d) == random.randint(kf, (K, 1), 0, d))
                g0 = gamma0
            else:                                                                    # [D-double Gibbs] one block per step
                bsel = jnp.mod(i + off, nblk); inb = blk_onehot[bsel]               # (d,)
                forced = jnp.argmax(random.uniform(kf, (K, d), dtype) * inb, axis=1)  # a random coordinate of the block
                mask = ((random.uniform(kc, (K, d), dtype) < cr) & inb) | (jnp.arange(d) == forced[:, None])
                g0 = gamma_blk[bsel]
            g = g0 * jnp.exp2(random.uniform(kg, (K, 1), dtype, *log2_gamma))
            g = jnp.where(random.uniform(kj, (K, 1), dtype) < p_jump, 1.0, g)
            prop = x + mask * (g * (donor[a] - donor[b]) + jitter * random.normal(ke, (K, d), dtype))
            if vswap is not None:                                                     # [mbhb-speed]
                prop = jnp.where(random.uniform(ks, (K, 1), dtype) < p_swap, vswap(x), prop)
            lp = vlog_density(jnp.clip(prop, 0.0, 1.0), aux)
            ok = jnp.all((prop > 0) & (prop < 1), axis=1) & (lp > lstar)
            return (jnp.where(ok[:, None], prop, x), jnp.where(ok, lp, lx)), ok.mean()
        (x, lx), acc = lax.scan(move, (start, l_start), (random.split(key, n_steps), jnp.arange(n_steps)))
        return x, lx, acc.mean()

    def body(s, aux):
        key, logx, logz, it, u, logl, dead_u, dead_l, accs = s
        key, k_par, k_start, k_move = random.split(key, 4)
        order = jnp.argsort(logl); u, logl = u[order], logl[order]
        lstar = logl[K - 1]
        dlogx = -1.0 / n_alive
        logz = jnp.logaddexp(logz, logsumexp(logl[:K] + logx + jnp.cumsum(dlogx) - dlogx + jnp.log(-jnp.expm1(dlogx))))
        dead_u = lax.dynamic_update_slice(dead_u, u[:K], (it * K, jnp.zeros_like(it)))
        dead_l = lax.dynamic_update_slice(dead_l, logl[:K], (it * K,))
        pool, lpool = u[K:K + 2 * H].reshape(H, 2, d), logl[K:K + 2 * H].reshape(H, 2)
        par = random.randint(k_par, (), 0, 2)
        start = random.randint(k_start, (K,), 0, H)
        x, lx, acc = de_moves(k_move, lstar, pool[start, par], lpool[start, par], pool[:, 1 - par], aux)
        accs = accs.at[it].set(acc)
        return (key, logx + dlogx.sum(), logz, it + 1, jnp.concatenate([x, u[K:]]), jnp.concatenate([lx, logl[K:]]),
                dead_u, dead_l, accs)

    def cond(s):
        _, logx, logz, it, _, logl, _, _, _ = s
        live = logsumexp(logl) - jnp.log(N) + logx
        return (it < max_iter) & (jnp.logaddexp(logz, live) - logz > dlogz)

    @jax.jit
    def _run(key, u, logl, logx0, aux):
        s = (key, jnp.asarray(logx0, dtype), jnp.array(-jnp.inf, dtype), jnp.zeros((), jnp.int32), u, logl,
             jnp.zeros((max_iter * K, d), dtype), jnp.zeros(max_iter * K, dtype), jnp.zeros(max_iter, dtype))
        return lax.while_loop(cond, lambda s_: body(s_, aux), s)

    vlog_density_jit = jax.jit(vlog_density)
    LOGX0 = dict(value=0.0, err=0.0)

    def initial_live(key, aux):
        us, ls, n_drawn = [], [], 0
        while sum(len(x) for x in us) < N:
            key, k = random.split(key)
            u = random.uniform(k, (N, d), dtype); l = np.asarray(vlog_density_jit(u, aux))   # [mbhb-speed] chunks of N
            ok = np.isfinite(l); n_drawn += len(ok)
            us.append(np.asarray(u)[ok]); ls.append(l[ok])
        n_ok = sum(len(x) for x in us); f = n_ok / n_drawn
        LOGX0.update(value=float(np.log(f)), err=float(np.sqrt((1 - f) / n_ok)))
        TIMES["n_drawn"] = int(n_drawn)                  # [calls] likelihood evaluations of the initial draws
        return jnp.asarray(np.concatenate(us)[:N], dtype), jnp.asarray(np.concatenate(ls)[:N], dtype)

    TIMES = {}
    COMPILED = {}

    def run(key, aux):
        """[mbhb-speed] ahead-of-time compile, then time the sampling loop alone"""
        import time
        k_init, k_run = random.split(key)
        # [mbhb-speed, rung 07] a float32 sampler is traced with 64-bit types off (speed-limit rung 07)
        with jax.enable_x64(dtype != jnp.float32):
            aux = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else
                                         (jnp.asarray(a, jnp.complex64 if dtype == jnp.float32 else jnp.complex128)
                                          if jnp.iscomplexobj(a) else a), aux)
            t0 = time.perf_counter(); u, logl = initial_live(k_init, aux); TIMES["init_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            if "prog" not in COMPILED:                     # one compile per sampler instance (shapes fixed)
                COMPILED["prog"] = _run.lower(k_run, u, logl, LOGX0["value"], aux).compile()
            TIMES["compile_s"] = time.perf_counter() - t0
            t0 = time.perf_counter(); s = jax.block_until_ready(COMPILED["prog"](k_run, u, logl, LOGX0["value"], aux))
            TIMES["sample_s"] = time.perf_counter() - t0
        return s

    def finish(s):
        _, _, _, it, u, logl, dead_u, dead_l, accs = s
        it = int(it); order = np.argsort(np.asarray(logl, float))
        U = np.concatenate([np.asarray(dead_u[:it * K], float), np.asarray(u, float)[order]])
        L = np.concatenate([np.asarray(dead_l[:it * K], float), np.asarray(logl, float)[order]])
        n = np.concatenate([np.tile(N - np.arange(K), it), N - np.arange(N)]).astype(float)
        rs = np.random.default_rng(7)
        lt = np.log(rs.random((200, len(n)))) / n
        sims = np.logaddexp.reduce(L + np.cumsum(lt, 1) - lt + np.log(-np.expm1(lt)), axis=1) + LOGX0["value"]
        dl = -1.0 / n; logw = L + np.cumsum(dl) - dl + np.log(-np.expm1(dl)) + LOGX0["value"]
        return dict(u=U, logw=logw, logZ=float(np.logaddexp.reduce(logw)),
                    logZ_err=float(np.hypot(sims.std(), LOGX0["err"])), it=it, logX0=LOGX0["value"],
                    acc=np.asarray(accs[:it]), times=dict(TIMES),
                    calls=int(TIMES.get("n_drawn", N)) + it * K * n_steps)   # [calls] every likelihood evaluation of the run
    return run, finish
