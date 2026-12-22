"""EXACT-LIKELIHOOD VARIANT (exact_kg.ExactKG replaces relative binning; see run_sbi_fast.py for the fast pipeline).
Final single-source NS runs on the collaborator's SBI injections and Radler (data from the lisa-falcon/mbhb-posteriors dataset), compiled ONCE per process.

Changes w.r.t. run_batch.py (the first 100-event batch):
  * likelihood = the collaborator's processing chain (model_chain: turn-on at each sample's own f_lo, Tukey window, band) on the FULL
    band; exact float64 chain in the final importance weights (no per-event PSD-inflation cut);
  * one compiled program for all events (data, fiducials, reference times are arrays): ~1 min per run after the first;
  * light sources (search log10_Mc < --f64-below) run the same sampler in float64 (the float32 PhenomD phase is too coarse there);
  * N seeds per event (default 2) -> seed agreement as a per-event convergence check; missed-peak check (validation only);
  * single-source Lfrr chart + sky-mode involutions (model_rbN.LfrrN with K = 1), DE nested sampling, no blocks (one source).
Output: <out>/<event>/<tag>/seed<k>.{json,npz} (samples in our theta11 convention).
    python run_sbi_fast.py --events 9,15,21 [--seeds 1,2] [--tag ns_fast_chain]"""
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "speed" / "lib")); sys.path.insert(0, str(ROOT / "speed" / "ladder" / "D_double"))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
import de_ns2, ns_driver, model, search, sbi_event
import exact_kg
import fast_response as frr
import model2 as M, model_rbN as RN, model_chain as MCH
from mbhb_ns import response as resp
from mbhb_ns.params import PARAM_NAMES_11 as N11
from mbhb_sbi import data as sbdata
ap = argparse.ArgumentParser(); ap.add_argument("--events", default="40"); ap.add_argument("--seeds", default="1,2")
ap.add_argument("--out", default="runs", help="output folder: <out>/<event>/<tag>/seed<k>.{json,npz}")
ap.add_argument("--tag", default="ns_fast_chain"); ap.add_argument("--search", default="16384,64,400")
ap.add_argument("--s1", default="1024,512,33"); ap.add_argument("--s2", default="4096,1024,66"); ap.add_argument("--n-bins", type=int, default=256)
ap.add_argument("--max-iter", type=int, default=3000); ap.add_argument("--p-swap", type=float, default=0.15)
ap.add_argument("--n-post", type=int, default=4000); ap.add_argument("--refit-n", type=int, default=128)
ap.add_argument("--f64-below", type=float, default=5.3, help="run in float64 when the search log10_Mc is below this")
ap.add_argument("--redo", action="store_true")
ap.add_argument("--n-search", type=int, default=2, help="independent search restarts; the best by the exact likelihood is kept")
ap.add_argument("--retries", type=int, default=2, help="truth-free retries (fresh searches, float64) when the exact-reweighting ESS < --min-ess")
ap.add_argument("--min-ess", type=float, default=0.3)
ap.add_argument("--sinb-range", default=None, help="lo,hi: restrict the sampler to sin(beta) in [lo,hi] (density -inf outside), for per-mode evidences")
ap.add_argument("--recentre", type=int, default=2, help="max re-centrings of the stage-2 binning on its own best point")
a = ap.parse_args()
log = lambda *x: print(*x, flush=True)
PI = float(np.pi); HW = 21600.0; TC0 = sbi_event.TC_ABS
e0 = sbi_event.frame(); fs, df, psd, T0 = e0["fs"], e0["df"], e0["psd"], e0["t0"]
assert abs(T0 + 43200.0 - TC0) < 1e-6
lisa = resp.build_lisa(); fsj = jnp.asarray(fs)
S = M.Setup(fs, df, psd, lisa, TC0, TC0 - HW, TC0 + HW); W = jnp.asarray(4 * df / psd)
box = {"log10_Mc": (5.0, 7.0), "eta": (0.05, 0.25), "log10_dL": (4.0, 5.5), "cos_iota": (-1.0, 1.0), "chi1": (-1.0, 1.0),
       "chi2": (-1.0, 1.0), "lambda": (-PI, PI), "beta": (-PI / 2, PI / 2), "psi": (0.0, PI / 2), "tc": (TC0 - HW, TC0 + HW)}
sk = dict(zip(["n_scan", "n_starts", "n_steps"], map(int, a.search.split(","))))
srch = search.make_searcher_fft(fs, df, psd, lisa, (-HW, HW), TC0, box, sky_prior="sphere", **sk)
grid = sbdata.make_grid()
CH = MCH.Chain(fs, np.flatnonzero(np.asarray(grid.band_mask)), grid.n_td, grid.dt, T0, frr.lisa_consts(lisa), np.asarray(grid.win))
def _ll_chain(p, d, dd):                                                # single-source exact chain likelihood, phase-marginalised
    g = CH.g_chain(p); ipw = lambda x, y: jnp.sum(jnp.conj(x) * y * W)
    return -0.5 * (dd + jnp.real(ipw(g, g))) + RN.log_i0(jnp.abs(ipw(g, d)))
ex1 = jax.jit(jax.vmap(_ll_chain, in_axes=(0, None, None)))
CHUNK = 256
def exact(P, d, dd):
    n = len(P); pad = (-n) % CHUNK; P = np.concatenate([P, np.repeat(P[-1:], pad, 0)])
    return np.concatenate([np.asarray(ex1(jnp.asarray(P[i:i + CHUNK]), d, dd)) for i in range(0, len(P), CHUNK)])[:n]
g_ml = jax.jit(lambda p: M.g_template(S, p))
st = model.Static(fs, df, TC0, box, lisa, n_bins=a.n_bins, sky_prior="sphere", tau_halfwidth=22500.0)
PROTO = {}


def build(fid, dorig, dd, dt):
    rb = exact_kg.ExactKG(CH, dorig * jnp.exp(2j * jnp.pi * fsj * T0)[:, None], W, TC0)   # exact chain, no relative binning
    C = RN.LfrrN([st], rb, [model.make_aux(st, dict(fs=fs, df=df, psd=psd, d=np.asarray(dorig * jnp.exp(2j * jnp.pi * fsj * T0)[:, None]), t0=T0), fid)])
    ax = C.aux(dt); ax["dd"] = jnp.asarray(dd, dt)
    return C, ax


def compiled(C, dt):
    key = str(dt)
    if key not in PROTO:
        ldens = C.log_density
        if a.sinb_range:                                                 # mode-restricted run: Z = integral over the region only
            lo_, hi_ = map(float, a.sinb_range.split(","))
            def ldens(c, ax, _f=C.log_density):
                sb = jnp.sin(jnp.stack(C.to_params(c, ax))[0, 7])
                return jnp.where((sb >= lo_) & (sb <= hi_), _f(c, ax), -jnp.inf)
        mk = lambda live: de_ns2.make_de_nested_sampler(ldens, C.NDIM, *map(int, live.split(",")), dtype=dt, max_iter=a.max_iter,
                                                        swap=C.swap, p_swap=a.p_swap)
        PROTO[key] = dict(s1=mk(a.s1), s2=mk(a.s2),
                          phys=jax.jit(jax.vmap(lambda c, ax: jnp.stack(C.to_params(c, ax)), in_axes=(0, None))),
                          dens=jax.jit(jax.vmap(lambda c, ax: C.log_density(c, ax), in_axes=(0, None))),
                          lp=jax.jit(jax.vmap(lambda c, ax: C.prior_part(c, ax), in_axes=(0, None))))
    return PROTO[key]


def chunked(f, U, ax, dtype):
    n = len(U); pad = (-n) % 512; U = np.concatenate([U, np.repeat(U[-1:], pad, 0)])
    return np.concatenate([np.asarray(f(jnp.asarray(U[i:i + 512], dtype), ax)) for i in range(0, len(U), 512)])[:n]


first = True
for item in a.events.split(","):                                       # injection numbers, or event names in the dataset (e.g. radler)
    if item.strip().isdigit():
        ev = int(item); name = f"injection_{ev:03d}"
    else:
        name = item.strip(); ev = 900 + sum(map(ord, name)) % 100     # fixed integer for the RNG keys and logs
    out = Path(a.out) / name / a.tag; out.mkdir(parents=True, exist_ok=True)
    e = sbi_event.load(name); truth = np.asarray(e["truth"], float)
    dwin = jnp.asarray(e["d"]); dorig = dwin * jnp.exp(-2j * jnp.pi * fsj * T0)[:, None]; dd = float(jnp.real(M.ip(S, dorig, dorig)))
    l_truth = float(exact(truth[None], dwin, dd)[0])
    for seed in map(int, a.seeds.split(",")):
        if (out / f"seed{seed}.json").exists() and not a.redo:
            old = json.loads((out / f"seed{seed}.json").read_text())
            if old.get("accepted", old["check"]["ess_fraction"] >= a.min_ess):    # redo results that fail the acceptance test
                continue
        attempts = []
        for att in range(1 + a.retries):
          T = {}; t_all = time.perf_counter(); t0 = time.perf_counter()
          cands = []
          for j in range(a.n_search):                                      # independent restarts, best by the exact chain likelihood
              r_ = srch(dwin, T0, jax.random.PRNGKey(1000 * ev + seed + 7919 * (j + a.n_search * att)))
              f_ = np.asarray(r_["fid"], float); cands.append((float(exact(f_[None], dwin, dd)[0]), f_, r_))
          l_s, fid, r = max(cands, key=lambda x_: x_[0]); T["search_s"] = time.perf_counter() - t0
          if a.sinb_range:                                                 # the search fiducial may lie outside the region: always refit
              l_s = -np.inf
          dt = jnp.float64                                                 # exact likelihood: always float64
          t0 = time.perf_counter(); C, ax = build(fid, dorig, dd, dt); P_ = compiled(C, dt)
          run1, fin1 = P_["s1"]; o1 = fin1(run1(jax.random.PRNGKey(seed + 31 * att), ax)); T["stage1_s"] = time.perf_counter() - t0
          t0 = time.perf_counter()
          ax64 = C.aux(jnp.float64); ax64["dd"] = jnp.asarray(dd)
          PP = chunked(P_["phys"], o1["u"][-a.refit_n:], ax64, jnp.float64)[:, 0]; PP[:, 5] += TC0
          lx = exact(PP, dwin, dd); l_refit = float(np.nanmax(lx)) if np.isfinite(lx).any() else -np.inf
          if l_refit < l_s:                                                # never refit to a point worse than the search fiducial
              log(f"inj {ev:03d} seed {seed}: stage-1 best lnL {l_refit:.1f} < search {l_s:.1f}; keeping the search fiducial")
          else:
              fid = PP[int(np.nanargmax(lx))]
          T["refit_s"] = time.perf_counter() - t0
          l_fid = float(exact(np.asarray(fid, float)[None], dwin, dd)[0]); T["stage2_s"] = 0.0; T["post_s"] = 0.0
          for rp in range(1 + a.recentre):                                 # stage 2, re-centred on its own best point if that beats the fiducial
            t0 = time.perf_counter(); C, ax = build(fid, dorig, dd, dt)
            run2, fin2 = P_["s2"]; o2 = fin2(run2(jax.random.PRNGKey(seed + 100 + 31 * att + 7 * rp), ax)); o2["logZ"] += C.lnz_offset
            T["stage2_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            w = np.exp(o2["logw"] - o2["logw"].max()); w /= w.sum(); rng = np.random.default_rng(1000 * ev + seed + 31 * att)
            U = o2["u"][rng.choice(len(w), 2 * a.n_post, p=w)]; Ur = np.asarray(np.asarray(U, np.float32 if dt == jnp.float32 else np.float64), float)
            l_rb = chunked(P_["dens"], Ur, ax, dt).astype(float); lp = chunked(P_["lp"], Ur, ax, dt).astype(float)
            ax64 = C.aux(jnp.float64); ax64["dd"] = jnp.asarray(dd)
            PP = chunked(P_["phys"], Ur, ax64, jnp.float64)[:, 0]; PP[:, 5] += TC0
            l_ex = exact(PP, dwin, dd)
            dl = l_ex - (l_rb - lp); fin = np.isfinite(dl); rw = np.where(fin, np.exp(dl - dl[fin].max()), 0.0)
            check = dict(ess_fraction=float(rw.sum() ** 2 / np.sum(rw ** 2) / fin.sum()), dlogZ=float(dl[fin].max() + np.log(rw[fin].mean())),
                         d_sd=float(dl[fin].std()), n_nonfinite=int((~fin).sum()))

            T["post_s"] += time.perf_counter() - t0
            j_ = int(np.nanargmax(l_ex))
            if l_ex[j_] <= l_fid + 5.0 or rp == a.recentre:
                break
            log(f"inj {ev:03d} seed {seed}: stage-2 best lnL {l_ex[j_]:.1f} > fiducial {l_fid:.1f} + 5; re-centring the binning and rerunning stage 2")
            fid = PP[j_]; l_fid = float(l_ex[j_])
          sel = rng.choice(len(rw), a.n_post, p=rw / rw.sum()); T["total_s"] = time.perf_counter() - t_all
          attempts.append(dict(attempt=att, dtype=str(dt.__name__), search_lnL=l_s, ess_fraction=check["ess_fraction"], iters=[o1["it"], o2["it"]],
                               logZ_exact=o2["logZ"] + check["dlogZ"], total_s=T["total_s"]))
          ok = (check["ess_fraction"] >= a.min_ess) and (float(l_ex[sel].max()) >= l_s - 5.0)   # truth-free acceptance
          attempts[-1]["post_max_minus_search"] = float(l_ex[sel].max()) - l_s
          if ok:
              break
          log(f"inj {ev:03d} seed {seed}: attempt {att} rejected (rwESS {check['ess_fraction']:.3f}, post max - search lnL "
              f"{attempts[-1]['post_max_minus_search']:+.1f}, it {attempts[-1]['iters']}); retrying in float64 with fresh searches")
        Ps = PP[sel]
        summ = dict(event=name, seed=seed, logZ_exact=o2["logZ"] + check["dlogZ"], logZ_err=o2["logZ_err"], check=check, times=T,
                    iters=[o1["it"], o2["it"]], hit_max_iter=bool(o2["it"] >= a.max_iter), dtype=str(dt.__name__), includes_compile=first,
                    attempts=attempts, n_attempts=len(attempts), accepted=bool(ok),
                    fid_search=np.asarray(r["fid"]).tolist(), fid_refit=fid.tolist(), lnL_truth=l_truth, lnL_post_max=float(l_ex[sel].max()),
                    truth_minus_postmax=l_truth - float(l_ex[sel].max()), missed_peak=bool(l_truth - float(l_ex[sel].max()) > 10),
                    pit={n: float(np.mean(Ps[:, N11.index(n)] <= (truth[N11.index(n)] % (PI / 2) if n == "psi" else
                                                                ((truth[N11.index(n)] + PI) % (2 * PI) - PI if n == "lambda" else truth[N11.index(n)]))))
                         for n in ["log10_Mc", "eta", "chi1", "chi2", "lambda", "beta", "log10_dL", "cos_iota", "psi", "tc"]},
                    truth=truth.tolist(),
                    settings=dict(model="collaborator chain, full band", search=a.search, s1=a.s1, s2=a.s2, n_post=a.n_post, p_swap=a.p_swap,
                                  f64_below=a.f64_below, n_search=a.n_search, retries=a.retries, min_ess=a.min_ess,
                                  prior="SBI box, uniform sky (sphere), t_c +-6 h"),
                    provenance=ns_driver.provenance())
        (out / f"seed{seed}.json").write_text(json.dumps(summ, indent=1, default=float))
        np.savez_compressed(out / f"seed{seed}.npz", params=Ps, l_exact=l_ex[sel], truth=truth)
        log(f"inj {ev:03d} seed {seed}: [{len(attempts)} attempt{'s' if len(attempts) > 1 else ''}] lnZ {summ['logZ_exact']:.2f} rwESS {check['ess_fraction']:.3f} {summ['dtype']} it {summ['iters']} "
            f"truth-postmax {summ['truth_minus_postmax']:+.2f}{' MISSED' if summ['missed_peak'] else ''} total {T['total_s']:.1f} s"
            + (" [compile]" if first else ""))
        first = False
