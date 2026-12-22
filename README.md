# mbhb-ns

Nested sampling of massive black hole binaries in LISA. This is the code, and only the code, behind the nested
sampling posteriors in the [`lisa-falcon/mbhb-posteriors`](https://huggingface.co/datasets/lisa-falcon/mbhb-posteriors)
dataset: the 100 simulated injections, the Radler event, and the two- and three-source events in which the signals
overlap in time. Every other part of the development code has been removed, and the code that remains is unchanged,
such that (on the same hardware and with the same settings) it gives bit-for-bit the same samples as the code that
produced the published runs.

The analysis works as follows: an FFT search over the merger time and the intrinsic parameters finds the peak of the
likelihood, a relative binning of the likelihood is built around it (in single precision on the GPU), and
differential-evolution nested sampling explores the posterior in coordinates adapted to the sky and polarisation
degeneracies, with explicit moves between the reflected sky modes. The samples are then reweighted with the exact
likelihood of the collaborator's processing chain (turn-on, Tukey window, band, whitening) in double precision. For
several sources, the likelihood is that of the sum of the signals, the phases are marginalised jointly, and the
sampler moves one source at a time (Gibbs blocks per source).

## Installation

```bash
uv sync
```

installs the pinned environment (JAX with CUDA 12, the fork of BlackJAX we use, ripple and GW_response at the
commits we ran with). The event data are downloaded from the dataset on first use, through `huggingface_hub`.

## Running

The single-source events (injections are given by number, other events by name):

```bash
cd speed/events/sbi_batch
python run_sbi_fast.py --events 0,1,2 --seeds 1,2          # the default route
python run_sbi_fast.py --events radler --seeds 1,2,3,4 --f64-below 7 --n-search 8 --retries 3 \
    --s1 2048,512,66 --s2 8192,1024,132                    # the settings of the published Radler runs
python run_sbi_exact.py --events 25 --seeds 1,2 --n-search 4 --retries 0 --recentre 0
```

`run_sbi_exact.py` runs the same sampler on the exact likelihood (no relative binning), in double precision. The
output goes to `runs/<event>/<tag>/seed<k>.{json,npz}` (`--out`, `--tag`): the posterior samples in our parameter
convention, the evidence after reweighting, and the checks that decide whether a run is accepted (the effective
sample size of the reweighting, and whether the posterior reaches the likelihood of the search).

The overlapping events, with the same prior on every merger time (within 6 hours of the centre of the window) and
the times ordered:

```bash
cd speed/ladder/D_double
python run_fastN.py --event two_source_ovl --ordered --blocks source --seeds 1,2 \
    --search 16384,64,400 --s1 2048,512,66 --s2 8192,1024,176 --n-post 4000
python run_fastN.py --event three_source_ovl --ordered --blocks source --seeds 1,2,3,4 \
    --search 4096,16,200 --s1 2048,512,66 --s2 8192,1024,198 --n-post 4000
```

which write to `runs/<event>/D-<settings>-seed<k>.{json,npz}`. The evidence includes the factor $K!$ of the ordered
prior.

## The published runs

Most injections were run with the default route. A few needed more, in each case because a run failed the checks
above, and the settings that fixed them were:

| Events | Runner and settings |
|---|---|
| 015, 018, 029, 041, 062, 077, 083, 087 | `run_sbi_fast.py --f64-below 7 --n-search 8 --s1 2048,512,66 --s2 8192,1024,132` |
| 007, 069, 098 | `run_sbi_fast.py --n-bins 512` or `1024`, `--n-search 4 --f64-below 7 --retries 0 --recentre 3` (pooled with default runs) |
| 009 | `run_sbi_fast.py --s2 4096,1024,198 --n-bins 1024 --n-search 4 --f64-below 7 --retries 0 --recentre 3` |
| 025, 034, 090, 094 | `run_sbi_exact.py --n-search 4 --retries 0 --recentre 0` |
| 050 | `run_sbi_exact.py`, as above, and with `--s2 4096,1024,198` |
| 078, 099 | `run_sbi_exact.py --s2 8192,1024,132` (078) or `--s2 8192,1024,198 --n-search 8` (099) |

The six injections that were redrawn (002, 013, 061, 068, 080 and 095) were run under the names
`injection_0XX_r6`, which sets their random keys: passing the same names (e.g. `--events injection_002_r6`) reproduces
them, and the suffix is dropped when the data are loaded. The settings of every run are stored in its `json` file in
the dataset. Some of the earlier injection runs were made with earlier versions of the same runner (before the
re-centring of the binning and the float64 switch for light sources were added), so these reproduce statistically
rather than bit for bit.

## Layout

- `speed/events/sbi_batch/`: the single-source runners (`run_sbi_fast.py`, `run_sbi_exact.py`, and the exact
  inner products of `exact_kg.py`).
- `speed/ladder/D_double/`: the runner for several sources (`run_fastN.py`), the likelihood of the processing chain
  (`model_chain.py`), the relative binning and the coordinates for $K$ sources (`model_rbN.py`), and the templates
  and the joint phase marginalisation they use (`model2.py`, `model_rb2.py`).
- `speed/lib/`: the nested sampler (`de_ns2.py`, `ns_driver.py`), the search (`search.py`), the coordinates and prior
  of one source (`model.py`, `amp_marg.py`, `amp_rot.py`), the fast LISA response (`fast_response.py`,
  `lisa_frame.py`) and the loading of the events from the dataset (`sbi_event.py`).
- `mbhb_ns/`, `mbhb_sbi/`: the waveform, response, noise model and data grid that the above build on.
