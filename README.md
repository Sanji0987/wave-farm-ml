# Wave energy farms: where to build them and how to lay them out

Course project (data science / machine learning), BITS Pilani Dubai, 2026. Team: Surya, Rudra, Ibaad, Sanjith.

Two questions about a farm of CETO-like submerged buoys (5 m sphere, three tethers):

1. **Where to build?** ERA5 waves around southern India and Sri Lanka, 30–100 m deep. Wave power 0.49·Hs²·Te, the buoy's power curve from a wave-farm simulator, and Model 1, a screen for where ERA5 can't be trusted (logistic regression / random forest; it matches a distance-to-coast rule, it doesn't beat it).
2. **How to lay out 49 buoys?** The UCI *Large-scale Wave Energy Farm* dataset of simulated layouts. A per-buoy model (40 neighbourhood features in the wave's frame → 300 gradient-boosted trees) predicts each buoy's power; near-identical "twin" layouts are kept on one side of the train/test split (GroupKFold) so scores are fair.

Headline results and every number: [`docs/results.md`](docs/results.md). Sources: [`docs/references.md`](docs/references.md).

## What's in this repo
| Path | What it is |
| --- | --- |
| `pipeline/uci_geometry.py` | Exact repeats, wave frame, front/middle/back power, near-twin pairs and families, leak share |
| `pipeline/train_perbuoy.py` | 40 per-buoy features, 5-fold GroupKFold (by layout, by family), final model, tree export |
| `pipeline/era5_sites.py` | ERA5 wave power per cell, joined to coastal cells 30–100 m deep, GEBCO land mask |
| `pipeline/era5_six_sites_subset.py` | Small ERA5 file around the six recommended sites |
| `analysis/model_comparison.py` | Linear vs quadratic vs boosted trees on the same fair split |
| `analysis/deck_figures.py` | Figures used in the presentation |
| `demo/wave_farm_demo.ipynb` | Live demo notebook (runs in under a minute on a 2,000-layout subsample) |
| `demo/Wave_Farm_Lab.html` | Interactive offline demo: drag buoys, the model predicts power live in the browser |
| `model1/` | Model 1 (where ERA5 can't be trusted): `pick_stations.py` (NOAA buoy stations), `era5_download.py` (ERA5 via the CDS API), `geometry.py` (coastline/depth features from GEBCO: distance to coast, slope, fetch rose), `build_pairs.py` (buoy + ERA5 + geometry → `pairs.csv`), `shelter_classifier.py` (logistic regression and random forest, leave-one-region-out, AUC: the original 28-feature models), `model1_five_features.py` (re-check on the 5 features in `station_summary.csv`, plus the distance-to-coast baseline) |
| `simulator/` | Our scripts around the third-party simulator: `climate.m` (sea-state tables as in the simulator's `Main.m`), `run_batch.m` (simulate many layouts in one session, used by the loop; env `SIM_EXACT=1` = bug-free integrals, see [the cache bug](#simulator-cache-bug-ec4-checks)), `sim_vec/` (vectorised simulator: `vecIntegrals.m` + `arraySubmergedSphereParfor_vec.patch`), `nocache_bugcheck.patch` (the original with exact cache keys, for the bug check), `run_orig.m` (simulate any layout with a given PTO stiffness/damping and interaction cut-off kR), `kR_cutoff.patch` (one-line change making kR settable), `best_rows.py`, `ds_iso.py` (pull layouts and the lone-buoy power out of the dataset) |
| `pipeline/common.py` | Shared loader and the 40 per-buoy features (vectorised; identical to `train_perbuoy.py`, checked by `python3 pipeline/common.py`) |
| `loop/closed_loop.py` | Closed loop rebuilt 25 Nov 2026: model proposes layouts (hill climb on the model), simulator scores them (`simulator/run_batch.m`, parallel Octave workers), retrain with the new layouts; also tracks a never-retrained model. `mode random` / `rules` are the model-free controls with the same budget. **Not yet run on the real simulator.** With a stand-in simulator (`SIM_STUB=1`) the two controls ran end to end; the loop mode has not completed a test run. EC4 additions: per-run simulation cache (restarts resume), partial record after each round, `SIM_EXACT` recorded and checked against the reference, layout descriptors (buoys moved, distance to the nearest dataset layout). **Run 2 (2A cache-faithful, 2B bug-free) is set up but not run.** |
| `ec4/` | EC4 checks: `collisions.py` (exact colliding-key count per layout + fast screen), `jobs.py` (job lists for the scan, rescores and bests; builds `scan.csv`), `sim_jobs.py` (parallel, resumable runner for `run_batch.m`), `analyse_ec4.py` (summary tables), `run_all.sh` (steps a–e unattended), `run_full.sh` (closed-loop run 2), `reference_best.json` / `reference_bugfree.json` (run 2A / 2B references). The shell scripts are kept as they were run, with paths for the original working folder |
| `results/ec4/` | `scan.csv` (per-layout dataset scan: dataset, cache-faithful and bug-free power, inflation) and `summary.md` (summary tables). **Provisional**: the scan stopped at 90% |
| `transfer/` | Transfer tests for the per-buoy model (`transfer.py`: Perth 49 → 100, Sydney 49 → 100, Perth ↔ Sydney); `wec_audit_early.py` is the first version (duplicates, leak and transfer on simpler features) |
| `checks/dataset/` | Independent re-check of the dataset numbers (rows, repeats, thirds, twins) |
| `checks/published_pipeline/` | Re-implementation of the published pipeline and the raw-coordinate / shape-feature models under random, exact-grouped and family-grouped splits (`prep.py`, `cv.py`; needs LightGBM) |
| `checks/era5_sites/` | Independent re-check of the ERA5 and site numbers (band cells, six sites, periods, independent-site count, GEBCO depths) |
| `demo/src/` | How the demo is built: `wfm_core.js` (features + tree walk in JavaScript, identical to Python), `export_demo_data.py`, `build_demo.py`, `app.html`, `verify_js.js`, `optimise_layout.js`, `test_demo.js` |

## Simulator cache bug (EC4 checks)
The original simulator (`arraySubmergedSphereParfor.m`) caches its interaction integrals in a `containers.Map` keyed by the number `173*(173*(173*(23*p) + s) + nu) + R`. Different integrals (p, nu, R) can get the same key: for example R = 400 m and R = 54 m with nu two apart (400 − 54 = 2·173). The first value computed is then reused for the other one. The bug only ever adds power.

- **Bug check** (`simulator/nocache_bugcheck.patch` gives every integral an exact string key). On a 3-buoy layout with spacings of 54 m and 400 m, the original gives 371,249.95 W with the cache and 368,882.18 W without it (+0.64%, up to 2.5% per buoy). A control layout (61.3 m / 412.9 m) gives identical results.
- **Vectorised simulator** (`simulator/sim_vec/`). It computes all the integrals at once (`vecIntegrals.m`) and is about 30× faster (3.4 s vs 108 s on the bug-check layout). By default it reproduces the original's cache exactly ("cache-faithful"). With `SIM_EXACT=1` it is bug-free. It matches the original in both modes to within 6e-10.
- **Dataset scan** (`ec4/`, results in [`results/ec4/`](results/ec4/)). The scan covered the 578 layouts with colliding keys plus 100 random unaffected layouts, each simulated cache-faithful and bug-free at kR 100. Provisional results from 1,218 of 1,356 simulations: the bug inflates the 557 affected elite-family layouts by 2.33% on average (range 2.27–2.38%). It inflates the dataset's best layout (row 9211) by 2.62% (4,176,339 → 4,069,695 W), the most of any elite layout measured. Rankings after correcting for the bug, and the open questions, are in [`results/ec4/summary.md`](results/ec4/summary.md).
- **Closed-loop run 2: set up, not run.** Run 2A (six runs, cache-faithful) and run 2B (the same six runs bug-free, reference = bug-free row 9211, 4,069,694.7 W) are steps b–d of `ec4/run_all.sh`, using `ec4/run_full.sh`. The run was stopped during the scan (step a), so steps b–e haven't run. One decision is open before 2B: keep row 9211 as its reference, or switch to the best bug-free dataset layout (see `results/ec4/summary.md` §4).

Both patches apply to a fresh copy of the simulator (`patch -p1 -d sim < simulator/nocache_bugcheck.patch`). They already include the kR change, so don't also apply `kR_cutoff.patch`.

## Not in this repo
- **Data** (download it yourself, see [`data/README.md`](data/README.md)): UCI layouts, ERA5, GEBCO, the coastal-cell table.
- **The wave-farm simulator**: third-party MATLAB code (Sergiienko, MATLAB Central File Exchange #71840, BSD licence), run in GNU Octave.
- **Code lost in a workspace reset in October 2026 and not yet rebuilt**: the simulator calibration search, the Gaussian-process comparison and the site-energy calculation. Their results, and the October loop's, are recorded in `docs/results.md`, tagged as not re-checked (the October loop's layouts were lost too, so the rebuilt loop gives new numbers, not the same ones). The `checks/` scripts were written in the 13 Nov 2026 re-check to reproduce the other lost analyses.

## Run it
```bash
pip install -r requirements.txt
# question 2: layouts (put WEC_Perth_49.csv from the UCI zip in data/)
python3 -I pipeline/uci_geometry.py data/WEC_Perth_49.csv out
python3 -I pipeline/train_perbuoy.py out cv          # ~10-20 min on a laptop
python3 -I analysis/model_comparison.py out
# question 1: waves (ERA5 NetCDF, coastal cells, GEBCO tile in data/)
python3 -I pipeline/era5_sites.py data/era5_wave_srilanka.nc data/msr_cells.csv data/gebco_2026_n20.0_s-5.0_w70.0_e95.0.nc out
# Model 1 (needs internet for NOAA + a CDS account for ERA5; GEBCO tile in gebco/)
# order: pick_stations.py -> era5_download.py -> build_pairs.py -> shelter_classifier.py (see each script's docstring for arguments)
# transfer tests (all four UCI csv files in data/)
python3 transfer/transfer.py data out/transfer.json
# simulator (GNU Octave + octave-netcdf; simulator unzipped to sim/, kR_cutoff.patch applied)
octave simulator/climate.m sim out sim          # args: simulator dir, output dir, dir with the HCtimeseries .nc files
octave simulator/run_orig.m sim out/climate_Perth.mat layout.csv 407400 96500 200 result.txt
# closed loop (slow: ~30 min per 49-buoy layout in Octave; run on a many-core machine)
python3 loop/closed_loop.py data/WEC_Perth_49.csv sim out/climate_Perth.mat out/loop loop 1      # also: random 1, rules 1
WORKERS=12 python3 loop/closed_loop.py ...                                                  # parallel Octave processes
# demo
jupyter notebook demo/wave_farm_demo.ipynb           # or open demo/Wave_Farm_Lab.html in a browser
```
