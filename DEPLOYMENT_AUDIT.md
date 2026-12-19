# Phase 4.75 — blind deployment simulation and predictability audit

## Scope and status

All target-dependent new work used January–August only (38,477 rows, through August 31). The frozen Phase 3 candidate/configuration and Phase 4 holdout files were preserved. September–October labels were not read, and no final predictions were made. The historical validation months below had previously informed development; they are replay diagnostics, not independent holdouts. Exact parameters, splits and machine-readable outputs are in `src/phase475_audit.py` and `results/phase475/experimental_results.csv`.

## Rolling deployment replay

The model and all preprocessing were fit once at each origin, then held fixed over the two-month prediction window. Same-day market medians used unlabeled rows from the corresponding evaluation window, matching the stated batch-inference assumption.

| Fit / prediction window | Rows | MAE ($) | RMSE ($) | Bias ($) | Typical MAE ($) |
|---|---:|---:|---:|---:|---:|
| Through April / May–June | 9,696 | 111.17 | 633.37 | -52.20 | 64.89 |
| Through June / July–August | 9,671 | 103.08 | 624.19 | -53.54 | 57.65 |

| Forecast horizon from fit cutoff | Rows | MAE ($) | RMSE ($) | Bias ($) | Typical MAE ($) |
|---|---:|---:|---:|---:|---:|
| May–June, days 1–30 | 4,735 | 90.22 | 554.88 | -6.67 | 50.66 |
| May–June, days 31–61 | 4,961 | 131.17 | 700.13 | -95.65 | 78.49 |
| July–August, days 1–30 | 4,747 | 99.23 | 637.39 | -31.45 | 50.27 |
| July–August, days 31–62 | 4,924 | 106.79 | 611.19 | -74.84 | 64.75 |

The first replay window has a marked horizon effect: late-window MAE is $40.95 higher and underprediction grows. This is not monotonic in the second window, so it suggests temporal calibration drift, not a universal fixed horizon penalty.

![Historical horizon error](results/phase475/historical_horizon_error.png)

## December feature shadow

Across all 19,367 replay rows, the chart-like path removed row-level market index and endpoint coordinates, restored coordinates from the fit-only city lookup, and supplied the same immutable same-day market context. Full-feature and reconstructed predictions were identical (maximum difference $0.00); incremental MAE was $0.00 on these recoverable rows. This isolates those two missing chart columns under the proposed enrichment procedure. It does not test a chart-only request without market context: that request is unsupported and must fail explicitly. The result also depends on the retrospective same-day aggregation assumption.

The chart-route analogue used dry van, 250–500 miles, 24,000–40,000 lb, and origin/destination within 150 miles of Lexington/Fort Wayne. It had only 9 rows in May–June (MAE $14.48) and 8 in July–August (MAE $19.42). Exact directed-lane counts were 3 and 6 (MAE $23.63 and $24.04). These samples are too small to establish route-specific reliability.

## Future-information falsification

For every prediction date in both replay windows, later-date market values were perturbed by +1,000 and later dates were removed from context. Earlier same-day predictions changed by at most `1.82e-12`. Reordering and 137-row partitioning with identical explicit context changed predictions by at most `9.10e-13`. These are floating-point noise. The market lag remains strictly prior-date; current-date median is contemporaneous and therefore requires the batch availability assumption.

## Joint city and temporal stress

The eight target-blind seed-42 held cities reused from Phase 2 were removed from every training origin and evaluated only on future rows involving those cities. This stress set and months previously informed development; it is not independent evidence. Date-block intervals condition on this fixed city set and do not capture city-sampling uncertainty.

| Replay window | Held-city rows | Ordinary temporal MAE ($) | City-excluded MAE ($) | Difference ($) | Paired 7-day date-block 95% CI |
|---|---:|---:|---:|---:|---:|
| May–June | 2,533 | 103.72 | 105.25 | +1.54 | [+0.74, +2.27] |
| July–August | 2,524 | 89.48 | 89.55 | +0.07 | [-0.46, +0.59] |

The joint penalty is small in these reused city splits, with the second interval including zero. This indicates that the model's supplied continuous coordinates retain useful signal when city history is removed; it does not resolve final-city generalization or future novel geography.

## Exceptional-price predictability

Exceptional events were RPM >$5 or <$0.50 (330/38,477 development labels, 0.86%). A chronological shallow boosting classifier using 13 engineered numeric inputs was refit at each monthly origin; average precision (AP) is compared with that month's event prevalence and a log-distance-only logistic baseline.

| Month | n / events | Prevalence | Model AP | Distance-only AP | Model AP − prevalence, 95% CI (pp) |
|---|---:|---:|---:|---:|---:|
| May | 4,913 / 39 | 0.794% | 0.682% | 0.758% | -0.203 to +0.105 |
| June | 4,783 / 46 | 0.962% | 0.993% | 1.222% | -0.214 to +1.554 |
| July | 4,912 / 46 | 0.936% | 0.871% | 0.848% | -0.162 to +0.136 |
| August | 4,759 / 43 | 0.904% | 1.227% | 1.222% | +0.054 to +1.249 |

The warning model exceeds prevalence in June and August, but a 1,000-replicate paired stratified bootstrap (conditioning on monthly event counts) gives broad intervals; only August's interval excludes zero. AP improvement over the distance-only baseline has a 95% interval containing zero in every month (May [-0.361, +0.097], June [-3.276, +1.380], July [-0.332, +0.275], August [-1.311, +1.067] percentage points). The one-month lift is not persistent, and no dependable alert is demonstrated.

Retrospective peer matching required same equipment, both endpoints within 200 miles, distance within `max(100 miles, 20%)`, absolute weight within `max(10,000 lb, 25%)`, daily market within 0.10, date within 30 days, and ordinary peer RPM 0.5–5. Among 250 high-RPM events, 163 had at least three comparables (median 4 peers); their median scaled-MAD peer dispersion was 0.055 RPM and median event/peer RPM was 3.44. Among 80 low-RPM events, 48 had at least three comparables (median 3 peers); corresponding values were 0.051 RPM and 0.21. Thus many extremes are far from nearby ordinary prices even after coarse matching. Matching uses retrospective labels and does not establish whether an event is corrupted or explained by unrecorded service conditions.

![Exceptional-price average precision](results/phase475/exceptional_event_ap.png)

## Business diagnosis

- **Relatively stronger region:** typical loads in the first 30 days of the historical windows had MAE around $50.27–$50.66. Whole-window temporal MAE was $103–$111, but results reflect development reuse.
- **Systematic weakness:** negative bias around -$52 over both windows; the first replay's latter month deteriorated to -$95.65 bias and $131.17 MAE. Rare high/low RPM events are poorly flagged.
- **Missing explanatory information:** quote/booking timestamps and market publication time, commodity and service/accessorial requirements, pickup/delivery appointment constraints, carrier capacity/positioning, customer/contract terms, competition/bid count, and whether the target is quoted or executed price. Their value remains a hypothesis; these experiments do not identify causal effects.
- **Potentially predictable subset:** high/low events are often distinct from nearby ordinary comparables, but the available feature classifier does not rank them above prevalence consistently. That gap suggests useful variables may be absent; it does not prove the tails are predictable.
- **Most valuable next data:** timestamped quote/market availability; quote outcome and version; commodity/service/accessorial codes; appointment/urgency; carrier/market capacity and bid competition. Preserve a privacy-safe city/route novelty indicator for monitoring.

## Limitations and reproducibility

Rolling periods, held cities and feature hypotheses were used during development, so reported replay differences are diagnostic only. The joint bootstrap reflects date blocks but not city-sampling variation. Matching tolerances are pragmatic and retrospective. The chart analogue has fewer than ten rows per window. These results do not establish an irreducible error floor or theoretical ceiling.

Run with `source phase-env.sh; python -W error::RuntimeWarning -m src.phase475_audit`. `results/phase475/experimental_results.csv` is the consolidated metric table; `audit_summary.json` records the frozen configuration hash, split sizes, seed, methods, and confirms no holdout access or final prediction generation.
