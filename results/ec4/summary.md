# EC4 checks: summary tables (provisional)

Copied from the EC4 progress note of 5 Dec 2026 (sections 1, 3, 4, 5). The dataset scan stopped at 1,218 of 1,356 simulations (90%); runs 2A/2B and the final analysis (`ec4/analyse_ec4.py`) have not run, so these numbers are provisional. Per-layout values: [`scan.csv`](scan.csv).

## 1. Where it stands

| Step | What | Status |
|---|---|---|
| a | Dataset scan: 578 affected + 100 random unaffected layouts, cache-faithful and bug-free, kR 100 (1,356 simulations) | **1,218 / 1,356 done (90%)**. Stopped by request at 17:54. |
| b | Run 2A (6 closed-loop runs, cache-faithful) + kR 200 rescore of each best | not started |
| c | Bug-free rescore of every 2A layout + reference, kR 100 and 200 | not started |
| d | Run 2B (6 runs, bug-free, reference 4,069,694.7 W) + bug-free kR 200 rescore of bests | not started |
| e | Analysis → `results_ec4/summary.md` + CSVs | not started (runs at the end) |

What's still missing from the scan: bug-free results for 37 elite layouts, 1 other affected layout, the dataset best (row 9211) and all 100 unaffected layouts. Every cache-faithful simulation is done.

Remaining work is about **2.4 hours** on 24 cores. Breakdown:

- rest of the scan: about 12 min
- 2A: about 50 min
- rescore: about 35 min
- 2B: about 50 min
- analysis: under 1 min

Measured simulation time with all 24 cores busy: **110 s per layout** (mean and median).

## 3. Scan results so far (kR 100, provisional)

### Cache-faithful simulation vs dataset power

| Group | Layouts done | Mean | Median | Range |
|---|---|---|---|---|
| Elite family, affected | 557 / 557 | −0.043% | −0.043% | −0.056% to −0.027% |
| Other affected | 21 / 21 | −0.100% | −0.057% | −0.943% to −0.026% |
| Unaffected (random 100, seed 0) | 100 / 100 | −0.025% | −0.053% | −0.101% to +1.941% |

The simulator reproduces the dataset closely. Both outliers are explained or flagged in §4.

### Inflation from the cache-collision bug (cache-faithful minus bug-free)

| Group | Pairs done | Inflation (W) mean / median / range | Inflation % mean / range | kW per buoy mean (p10–p90) / range |
|---|---|---|---|---|
| Elite family | 520 / 557 | 94,348 / 94,614 / 91,499–96,625 | 2.334% / 2.266–2.376% | 1.925 (1.893–1.949) / 1.867–1.972 |
| Other affected | 20 / 21 | 18,622 / 7,224 / 0–74,645 | 0.457% / 0.000–1.831% | 0.380 (0.036–0.795) / 0–1.523 |
| Dataset best, row 9211 | known | **106,644** (4,176,339.09 → 4,069,694.66) | **2.62%** | **2.176** |
| Unaffected | 0 / 100 | expected 0 (no colliding keys) | – | – |

**No layout has negative inflation**: the bug only ever adds power.

Unaffected layouts are expected to show 0. This was confirmed on the dry-run sample and on the bug check's control layout, but the 100 bug-free unaffected simulations weren't reached.

### Elite inflation per buoy vs each model's elite under-prediction

Elite inflation used here: mean 1.925 kW/buoy (p10–p90 1.893–1.949).

| Model | Elite under-prediction (kW/buoy) | Share explained by the inflation |
|---|---|---|
| per-buoy | 1.6 | ~120% (more than all of it) |
| shape | 1.6–1.7 | ~113–120% (more than all of it) |
| published | 3.3–4.7 | ~41–58% |
| raw | 4.2–6.1 | ~32–46% |

For the dataset best alone (2.176 kW/buoy), the shares are higher:

| Model | Share explained |
|---|---|
| per-buoy | 136% |
| shape | 128–136% |
| published | 46–66% |
| raw | 36–52% |

### Ranking after correcting for the bug (provisional)

Method:

- Each affected layout's dataset power is multiplied by its bug-free / cache-faithful ratio.
- The 37 elite layouts without a bug-free result yet use the mean elite ratio.
- Unaffected layouts are unchanged.

| | Result |
|---|---|
| Top 5% (511 layouts) still in the top 5% after correction | **57 (11%)** |
| Dataset best (row 9211): rank | **1 → 268** |
| Row 9211's inflation among elite layouts | **the largest** of 521 (106.6 kW; next highest 96.6 kW) |
| New best after correction | **row 8440** (unaffected), 4,112,549 W (dataset rank 564) |
| Next | 9500 (4,110,699 W), 7755 (4,108,392 W), 6694 (4,106,441 W, see §4), 7016 (4,105,710 W) |

## 4. Findings to flag for Sanjith

1. **The dataset best is the most-inflated layout.** Its +106.6 kW (2.62%) inflation is higher than any of the other 520 elite layouts measured. Corrected for the bug, it falls to about rank 268, and only ~11% of the top 5% stay in the top 5%. The elite family's lead in the dataset is largely produced by the bug.
2. **The run-2B reference is probably not the best bug-free layout.** Run 2B measures gains against the bug-free re-simulation of row 9211 (4,069,694.7 W). Several unaffected layouts in the dataset are about 40 kW higher, for example row 8440 at 4,112,549 W. Unaffected layouts simulate within about 0.1% of the dataset. **Decision needed before step d runs:** keep row 9211 as the 2B reference (as planned, comparable with 2A), or switch to the best bug-free dataset layout. The planned setup is unchanged unless you say otherwise.
3. **578 affected is really 577.** Row 6858 is flagged by the fast screen (`count_collisions.py` logic), but its exact colliding-key count is 0, and the simulation confirms exactly 0 W inflation. All 557 elite layouts are still affected.
4. **Duplicate layout with conflicting powers in the dataset.** Row 4612 appears twice, at 3,678,978.2 W and 3,824,414.7 W (about 4% apart). The averaged dataset value is 3,751,696.5 W. The simulation gives 3,824,509.4 W, which matches the second entry to 0.002%.
5. **Row 6694 doesn't match the dataset.** It appears once in the dataset and is affected (276 colliding keys). Cache-faithful simulation: 4,079,790.2 W against the dataset's 4,118,611.4 W (−0.94%). Every other layout is within 0.1%. A possible cause, not checked: the original simulator kept its cache between layouts, so its value depended on run order.

## 5. Bug check (from STATE.md, marked "not yet shown to Sanjith")

| Layout | Original cache (W) | No cache (W) | Difference |
|---|---|---|---|
| Colliding | 371,249.95 | 368,882.18 | +0.64%, up to 2.5% per buoy |
| Control | – | – | identical |

The vectorised bug-free simulator matches the original no-cache version to 6.1e-10.

References re-simulated exactly:

| Reference | kR 100 (W) | kR 200 (W) |
|---|---|---|
| Cache-faithful | 4,176,339.094672 | 4,176,606.663917 |
| Bug-free | 4,069,694.657981 | 4,069,887.573547 |
