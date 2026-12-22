"""[K-source version of run_fast.py: model_rbN / LfrrN; --case ovl | ovl3; --boxes t_c box edges in hours]
Fast multi-seed runs on the two-source observation (full band, the collaborator's chain; as run_ovl.py --model chain),
compiled ONCE per process: the samplers, the chart/RB density, the exact-chain likelihood and the search are built
for the first seed and reused (all fiducial-dependent arrays are data, not trace constants). Seed 1 of a job carries
the compilation; later seeds measure the true per-run cost.
    python run_fast.py --seeds 1,2,3,4,5 --blocks source --search 4096,16,200 --s1 1024,512,33 --s2 2048,512,44 --n-post 2000
Writes out/ovl/D-fast-<config>-seed<k>.{json,npz} (same keys as run_ovl.py)."""
import argparse, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "lib"))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
import de_ns2, ns_driver, model, search
import fast_response as frr
import model2 as M, model_rbN as RN, model_chain as MCH
from mbhb_ns import response as resp
from mbhb_sbi import data as sbdata
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="1,2,3,4"); ap.add_argument("--event", default="three_source_ovl", help="event name in the dataset")
ap.add_argument("--out", default="runs", help="output folder: <out>/<event>/D-<config>-seed<k>.{json,npz}")
ap.add_argument("--boxes", default=None, help="t_c box edges in hours relative to TC (K+1 numbers); default -6,0,6 (K=2) / -6,0,1,6 (K=3)")
ap.add_argument("--ordered", action="store_true", help="every t_c in the full +-6 h window, with t_c1 < t_c2 < ...; ln Z gets + ln K!")
ap.add_argument("--blocks", default="source", choices=["none", "source"])
ap.add_argument("--search", default="16384,64,400", help="n_scan,n_starts,n_steps of the FFT search")
ap.add_argument("--s1", default="2048,512,66"); ap.add_argument("--s2", default="8192,1024,176"); ap.add_argument("--n-bins", type=int, default=256)
ap.add_argument("--max-iter", type=int, default=3000); ap.add_argument("--p-swap", type=float, default=0.15)
ap.add_argument("--n-post", type=int, default=2000); ap.add_argument("--refit-n", type=int, default=128)
a = ap.parse_args()
dt = jnp.float32; PI = float(np.pi); HW = 21600.0; TC0 = 24960000.0
OUT = Path(a.out) / a.event; OUT.mkdir(parents=True, exist_ok=True)
cfg = ("ord-" if a.ordered else "") + f"fastN-{a.blocks}-srch{a.search.replace(',', '_')}-s1_{a.s1.replace(',', '_')}-s2_{a.s2.replace(',', '_')}-np{a.n_post}"
log = lambda *x: print(*x, flush=True)
import sbi_event
z = sbi_event.load(a.event); T0 = float(z["t0"]); assert abs(T0 + 43200.0 - TC0) < 1e-6
TRUTH = np.atleast_2d(z["truth"]); KS = len(TRUTH)
EDGES = [float(x) * 3600.0 for x in (a.boxes.split(",") if a.boxes else ({1: "-6,6", 2: "-6,0,6", 3: "-6,0,1,6"}[KS]).split(","))]
assert len(EDGES) == KS + 1
LO = [-HW] * KS if a.ordered else EDGES[:-1]; HI = [HW] * KS if a.ordered else EDGES[1:]      # per-source t_c ranges
log(f"{KS} sources; " + ("shared t_c prior +-6 h, ordered" if a.ordered else f"t_c boxes (h): {[e / 3600 for e in EDGES]}"))
fs, df, psd = z["fs"], float(z["df"]), z["psd"]; lisa = resp.build_lisa()
dwin = jnp.asarray(z["d"]); fsj = jnp.asarray(fs); dorig = dwin * jnp.exp(-2j * jnp.pi * fsj * T0)[:, None]
S = M.Setup(fs, df, psd, lisa, TC0, TC0 - HW, TC0 + HW); dd = float(jnp.real(M.ip(S, dorig, dorig)))
box = {"log10_Mc": (5.0, 7.0), "eta": (0.05, 0.25), "log10_dL": (4.0, 5.5), "cos_iota": (-1.0, 1.0), "chi1": (-1.0, 1.0),
       "chi2": (-1.0, 1.0), "lambda": (-PI, PI), "beta": (-PI / 2, PI / 2), "psi": (0.0, PI / 2)}
sk = dict(zip(["n_scan", "n_starts", "n_steps"], map(int, a.search.split(","))))
srch = search.make_searcher_fft(fs, df, psd, lisa, (-HW, HW), TC0, {**box, "tc": (TC0 - HW, TC0 + HW)}, sky_prior="sphere", **sk)
_grid = sbdata.make_grid()
CH = MCH.Chain(fs, z["band_idx"], _grid.n_td, _grid.dt, T0, frr.lisa_consts(lisa), np.asarray(_grid.win))
W = jnp.asarray(4 * df / psd)
def _ll_chain(Pk):                                                     # Pk (K, 11) absolute t_c
    G = [CH.g_chain(Pk[k]) for k in range(KS)]; ipw = lambda x, y: jnp.sum(jnp.conj(x) * y * W)
    zz = jnp.stack([ipw(g, dwin) for g in G]); H = jnp.stack([jnp.real(ipw(g, g)) for g in G])
    X = jnp.stack([jnp.stack([ipw(G[j], G[k]) for k in range(KS)]) for j in range(KS)])
    return -0.5 * (dd + jnp.sum(H)) + RN.marg_phases(zz, X)
ex1 = jax.jit(jax.vmap(_ll_chain))
CHUNK = 256
def exact(P):                                                         # P (n, K, 11)
    n = len(P); pad = (-n) % CHUNK; P = np.concatenate([P, np.repeat(P[-1:], pad, 0)])
    return np.concatenate([np.asarray(ex1(jnp.asarray(P[i:i + CHUNK]))) for i in range(0, len(P), CHUNK)])[:n]
g_ml = jax.jit(lambda p: M.g_template(S, p))
sts = [model.Static(fs, df, TC0, {**box, "tc": (TC0 + LO[k], TC0 + HI[k])}, lisa, n_bins=a.n_bins, sky_prior="sphere",
                    tau_halfwidth=22500.0) for k in range(KS)]
b = dict(fs=fs, df=df, psd=psd, d=np.asarray(z["d"]), t0=T0)
BLOCKS = {"none": None, "source": np.repeat(np.arange(KS), 11)}[a.blocks]


def build(fids):
    rb = RN.RBN(S, dorig, fids, TC0, n_bins=a.n_bins, afac=CH.afac)
    auxs = [model.make_aux(sts[k], b, f) for k, f in enumerate(fids)]
    C = RN.LfrrN(sts, rb, auxs, ordered=a.ordered)
    ax = C.aux(dt); ax["dd"] = jnp.asarray(dd, dt)
    return C, ax


# ---- compile-once objects, built on a prototype chart (methods only read aux + fixed per-problem constants) ----
PROTO = {}
def samplers(C):
    if not PROTO:
        mk = lambda live: de_ns2.make_de_nested_sampler(C.log_density, C.NDIM, *map(int, live.split(",")), dtype=dt, max_iter=a.max_iter,
                                                        swap=C.swap, p_swap=a.p_swap, blocks=BLOCKS)
        PROTO.update(s1=mk(a.s1), s2=mk(a.s2), C=C,
                     phys=jax.jit(jax.vmap(lambda c, ax: jnp.stack(C.to_params(c, ax)), in_axes=(0, None))),
                     dens=jax.jit(jax.vmap(lambda c, ax: C.log_density(c, ax), in_axes=(0, None))),
                     lp=jax.jit(jax.vmap(lambda c, ax: C.prior_part(c, ax), in_axes=(0, None))))
    return PROTO
def chunked(f, U, ax, dtype):
    n = len(U); pad = (-n) % 512; U = np.concatenate([U, np.repeat(U[-1:], pad, 0)])
    return np.concatenate([np.asarray(f(jnp.asarray(U[i:i + 512], dtype), ax)) for i in range(0, len(U), 512)])[:n]


for seed in map(int, a.seeds.split(",")):
    T = {}; t_all = time.perf_counter()
    t0 = time.perf_counter()
    resid = dwin; found = []
    for k in range(KS):                                                 # search, subtract at the ML phase, repeat
        r_ = srch(resid, T0, jax.random.PRNGKey(seed + 17 * k)); fk = np.asarray(r_["fid"], float); found.append(fk)
        rorig = resid * jnp.exp(-2j * jnp.pi * fsj * T0)[:, None]
        gk = g_ml(jnp.asarray(fk)); zk = M.ip(S, gk, rorig)
        resid = (rorig - (zk / jnp.abs(zk)) * gk) * jnp.exp(2j * jnp.pi * fsj * T0)[:, None]
    fids = sorted(found, key=lambda f: f[5])
    in_box = [bool(TC0 + LO[k] <= f[5] <= TC0 + HI[k]) for k, f in enumerate(fids)]
    T["search_s"] = time.perf_counter() - t0
    CALLS = dict(search_scan=KS * sk["n_scan"], search_grad=KS * sk["n_starts"] * sk["n_steps"])   # one FFT-profiled waveform per scan point; one gradient per ascent step
    t0 = time.perf_counter(); C, ax = build(fids); T["build1_s"] = time.perf_counter() - t0
    P_ = samplers(C)
    t0 = time.perf_counter(); run1, fin1 = P_["s1"]; o1 = fin1(run1(jax.random.PRNGKey(seed), ax)); T["stage1_s"] = time.perf_counter() - t0
    CALLS["stage1"] = o1["calls"]
    t0 = time.perf_counter()
    ax64 = C.aux(jnp.float64); ax64["dd"] = jnp.asarray(dd)
    PP = chunked(P_["phys"], o1["u"][-a.refit_n:], ax64, jnp.float64); PP[:, :, 5] += TC0
    lx = exact(PP); CALLS["refit_exact"] = len(PP); k = int(np.nanargmax(lx)); fids = [PP[k, j] for j in range(KS)]
    T["refit_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); C, ax = build(fids); T["build2_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); run2, fin2 = P_["s2"]; o2 = fin2(run2(jax.random.PRNGKey(seed + 100), ax)); T["stage2_s"] = time.perf_counter() - t0
    CALLS["stage2"] = o2["calls"]
    o2["logZ"] += C.lnz_offset + (float(np.sum(np.log(np.arange(1, KS + 1)))) if a.ordered else 0.0)
    t0 = time.perf_counter()
    w = np.exp(o2["logw"] - o2["logw"].max()); w /= w.sum()
    rng = np.random.default_rng(seed); U = o2["u"][rng.choice(len(w), 2 * a.n_post, p=w)]
    Ur = np.asarray(np.asarray(U, np.float32), float)
    l_rb = chunked(P_["dens"], Ur, ax, dt).astype(float); lp = chunked(P_["lp"], Ur, ax, dt).astype(float)
    ax64 = C.aux(jnp.float64); ax64["dd"] = jnp.asarray(dd)
    PP = chunked(P_["phys"], Ur, ax64, jnp.float64); PP[:, :, 5] += TC0
    l_ex = exact(PP); CALLS["reweight_exact"] = len(PP); CALLS["reweight_surrogate"] = 2 * len(Ur)   # density + prior part
    dl = l_ex - (l_rb - lp); fin = np.isfinite(dl); rw = np.where(fin, np.exp(dl - dl[fin].max()), 0.0)
    check = dict(ess_fraction=float(rw.sum() ** 2 / np.sum(rw ** 2) / fin.sum()), dlogZ=float(dl[fin].max() + np.log(rw[fin].mean())),
                 d_sd=float(dl[fin].std()), n_nonfinite=int((~fin).sum()))
    sel = rng.choice(len(rw), a.n_post, p=rw / rw.sum())
    T["post_s"] = time.perf_counter() - t0
    T["total_s"] = time.perf_counter() - t_all
    T["iters"] = [o1["it"], o2["it"]]
    summ = dict(tag=f"{cfg}-seed{seed}", logZ_exact=o2["logZ"] + check["dlogZ"], logZ_err=o2["logZ_err"], check=check, times=T,
                includes_compile=bool(seed == int(a.seeds.split(",")[0])), calls=CALLS, calls_sampler=CALLS["stage1"] + CALLS["stage2"], hit_max_iter=bool(o2["it"] >= a.max_iter),
                n_sources=KS, search_in_box=in_box, tc_boxes_h=None if a.ordered else [e / 3600 for e in EDGES], tc_prior="shared +-6 h, ordered" if a.ordered else "boxes",
                settings=dict(model="chain", gibbs_blocks=a.blocks, search=a.search, s1=a.s1, s2=a.s2, n_post=a.n_post, seed=seed),
                provenance=ns_driver.provenance())
    (OUT / f"D-{cfg}-seed{seed}.json").write_text(json.dumps(summ, indent=1, default=float))
    np.savez_compressed(OUT / f"D-{cfg}-seed{seed}.npz", params=PP[sel], u=Ur[sel], truth=TRUTH,
                        **{f"p{k + 1}": TRUTH[k] for k in range(KS)}, l_exact=l_ex[sel])
    log(f"seed {seed}: search in boxes {in_box}; ln Z {summ['logZ_exact']:.2f}, rwESS {check['ess_fraction']:.3f}, it {T['iters']}, total {T['total_s']:.1f} s "
        f"(search {T['search_s']:.1f}, stage1 {T['stage1_s']:.1f}, refit {T['refit_s']:.1f}, stage2 {T['stage2_s']:.1f}, post {T['post_s']:.1f})"
        + (" [includes compile]" if summ["includes_compile"] else ""))
