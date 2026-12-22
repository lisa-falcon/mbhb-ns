"""Drop-in replacement for model_rbN.RBN that computes the per-source inner products <R_a, d> and <R_a, R_b> with the
exact collaborator chain (full band, time-domain taper + window, float64) instead of relative binning. The sampler's
chart and density code (model_rbN.LfrrN) are unchanged, so the NS likelihood is then the exact one: no surrogate,
no reweighting correction. Slower per call, but a reference rather than an approximation."""
import jax, jax.numpy as jnp, numpy as np
import fast_response as fr


class ExactKG:
    def __init__(self, chain, dwin, W, t_ref, K=1):
        self.ch, self.d, self.W, self.t_ref, self.K = chain, jnp.asarray(dwin), jnp.asarray(W), float(t_ref), K

    def aux(self, dtype=jnp.float64):
        return dict(d=self.d, W=self.W)

    def _rows(self, p):                                  # chain-processed unit-amplitude P and X templates, (2, M, 2)
        ch = self.ch
        q = p.astype(jnp.float64).at[5].add(self.t_ref)   # absolute t_c
        P, X = fr.templates_fast(q, ch.f_full, ch.lc)
        u = jnp.clip((ch.f_full / ch.f_lo_abs(q) - 1.0) / 0.1, 0.0, 1.0)
        tap = (0.5 - 0.5 * jnp.cos(jnp.pi * u))[:, None] * ch.origin_full[:, None]
        def proc(Y):
            S = jnp.concatenate([jnp.zeros((1, 2), Y.dtype), Y * tap], axis=0)
            td = jnp.fft.irfft(S, n=ch.n, axis=0) / ch.dt
            return ch.dt * jnp.fft.rfft(ch.win[:, None] * td, axis=0)[ch.band_idx]
        return [proc(P), proc(X)]

    def KG(self, ps, aux):
        R = jnp.stack([r for p in ps for r in self._rows(p)])                     # (2K, M, 2)
        Kv = jnp.sum(jnp.conj(R) * aux["d"][None] * aux["W"][None], axis=(1, 2))
        G = jnp.einsum("amc,bmc,mc->ab", jnp.conj(R), R, aux["W"])
        return Kv, G
