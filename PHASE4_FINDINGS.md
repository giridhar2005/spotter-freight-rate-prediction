# Phase 4 — independent evaluation and failure analysis

## Protocol and integrity

The frozen candidate hash is `f29e5e86f02bac93db1f8f1ae8fdd6c31f61c5f105899ae4ad50f5fcc674c30b`, matching the Phase 3 specification committed at `74dca3c`. Protocol was locked at `7b8ee93` before opening holdout labels. The blend and both components were fit on 38,477 January–August loads. The September–October holdout contains 9,523 loads across 61 days and was read for scoring once. No feature, model or parameter selection followed. No final-validation predictions were generated.

## Untouched holdout

Dollar errors, lower is better. Bias is mean prediction minus truth. Typical loads have target RPM in [0.5, 5].

| Frozen model/reference | n | MAE | RMSE | MAPE % | sMAPE % | Median AE | Bias | P90 AE | P95 AE | Typical n / MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50/50 economic blend | 9,523 | 139.69 | 643.66 | 6.05 | 5.31 | 60.24 | -113.09 | 200.54 | 273.87 | 9,433 / 93.56 |
| Economic OLS, market + lag + spatial | 9,523 | 150.20 | 647.29 | 6.45 | 5.74 | 68.26 | -124.96 | 224.38 | 306.48 | 9,433 / 104.12 |
| Economic Huber, recent | 9,523 | 130.76 | 640.80 | 5.72 | 4.96 | 52.54 | -101.23 | 180.69 | 248.93 | 9,433 / 84.59 |
| Median RPM reference | 9,523 | 229.10 | 670.66 | 10.49 | 9.88 | 115.72 | +40.93 | 476.40 | 674.27 | 9,433 / 184.20 |
| Original economic OLS | 9,523 | 147.02 | 646.23 | 6.38 | 5.68 | 63.65 | -120.35 | 219.38 | 301.64 | 9,433 / 100.93 |

The frozen blend MAE is $34.46 worse than its January–August development MAE of $105.23 (+32.7%); typical MAE rose $34.18 from $59.37 (+57.6%). RMSE rose $15.27 from $628.39 (+2.4%). The holdout's blend bias is $63.08 more negative than development's -$50.01. A single Huber component beats the frozen blend on this holdout. The frozen choice remains reported as selected; this holdout observation cannot be used to reselect it.

## Paired time-block uncertainty

5,000 paired circular calendar-day block replicates, seed 42; percentile 95% intervals. Differences are blend minus comparator. Seven-day primary intervals and fourteen-day block sensitivity are in `results/phase4/bootstrap.csv`.

| Comparison | Metric | Difference | 7-day 95% CI | 14-day 95% CI |
|---|---|---:|---:|---:|
| Blend − spatial lag OLS | MAE | -10.51 | [-14.56, -7.47] | [-14.93, -7.23] |
| Blend − spatial lag OLS | RMSE | -3.63 | [-5.33, -2.20] | see CSV |
| Blend − recent Huber | MAE | +8.93 | [+6.08, +12.53] | [+5.80, +12.97] |
| Blend − median RPM | MAE | -89.40 | [-103.75, -72.62] | see CSV |
| Blend − original OLS | MAE | -7.32 | [-10.40, -2.97] | [-10.71, -3.05] |

Intervals support a paired difference on these 61 days, especially relative to the weak RPM reference; the Huber component is clearly better on this sample. They do not establish future-year performance. There are only 61 dependent daily clusters, circular wrap joins endpoints, and block length changes interval width. Small RMSE gains over OLS should not be interpreted as important practical gains.

## Five consequential failure modes

1. **Underpricing over time and low market regimes — demonstrated, high business risk.** 8,535/9,523 predictions (89.6%) are below target; mean bias is -$113.09. Every one of 61 days has negative mean error. In October MAE is $137.07, typical MAE $83.80, bias -$107.31. 4,055 loads (42.6%) fall below training market-index P10; their typical MAE is $98.68 versus $89.74 in the remaining typical loads. Below the training minimum, 612 loads have MAE $173.25, bias -$161.87 and P95 error $349.79. Market and signed RPM have only a +0.318 daily correlation: association does not establish cause. Potential response is prospective calibration using newly labeled periods and monitoring bias by date/regime; no holdout calibration was performed.
2. **Rare exceptional prices dominate RMSE — demonstrated, high financial exposure.** The 67 high-RPM loads (> $5/mile; 0.70%) have MAE $6,033, P95 $13,690, and account for 86.56% of squared error. Twenty-three low-RPM loads (< $0.50/mile; 0.24%) have MAE $1,893. Combined tails are 89.1% of squared error; typical-load RMSE is $213.47 while overall RMSE is $643.66. Cause could be unusual service/equipment, label error, or both; supplied evidence cannot distinguish them. Preserve these valid observed targets; use quote-time uncertainty review and data-quality investigation as a future operational control.
3. **Long-haul dollar errors — demonstrated, material exposure.** At ≥1,500 miles, 2,701 loads (28.4%) have MAE $248.18, bias -$207.26, 50.39% of absolute-error sum, and 64.51% of squared-error sum. The 1,500–2,199 and 2,200+ bands have MAE $237.65 and $265.13. Typical-load MAPE is 4.25% and 4.40%; shorter-than-150-mile typical MAPE is 9.15%. Larger dollar errors reflect exposure and are not evidence that relative long-haul accuracy is worse. Consider distance-aware uncertainty limits and dollar-exposure review.
4. **Flatbed typical-load performance — demonstrated after coarse matching, moderate risk.** Flatbed typical MAE is $120.34 (n=1,760) versus dry van $81.76 (n=5,303) and reefer $100.06 (n=2,370). Matching distance × month × market regime across 26 sufficiently populated cells gives $121.95, $82.02 and $99.24 respectively; signed biases remain -$95.13, -$68.41 and -$80.59. This supports a conditional equipment difference, not its cause; commodity, service and equipment cost details are absent. Monitor equipment-specific errors and revisit only with additional labeled evidence.
5. **Batch-dependent market features — demonstrated, highest deployment blocker.** Fixed explicit complete market context produces the frozen predictions. The same rows supplied without shared context in batches of 17 change 9,523 predictions by >$0.01 (mean absolute change $18.53, max $142.83); batches of 1 change 61/61 sampled predictions (mean $20.79, max $61.65), and batches of 1,000 change 8,547 rows (mean $13.05, max $141.60). This results from deriving same-day median index from rows in each batch. Require a complete immutable date context and explicit context API for any deployment, or use a separately evaluated market-free model. Do not interpret partial-batch scores as valid model accuracy.

### Geography, weights, route findings

The final holdout has **zero unseen cities and zero outside-hull cities**, so it cannot establish performance for the eight unseen final-input cities (1,447 rows). There are 21 unseen directed routes: 19 with an observed reverse route have MAE $64.32; two with neither direction observed have MAE $143.41, too few for inference. The 577 unseen lane-equipment rows have typical MAE $106.21 versus $92.74 for seen combinations, with overlapping practical uncertainty and no matched causal estimate. Coordinate-hull vertices show raw typical MAE $127.49 versus $84.95 interior; matching distance × equipment × month reduces these to $93.76 versus $93.22 (36 cells, common support >99%). A boundary penalty is not established after this coarse match. Missing-weight n=65 and negative-weight n=59 show no reliable excess error; subgroup sizes are small. These findings do not remove the known geographic extrapolation risk from Phase 2/3 stress tests.

## Market availability verdict

The feature-only final inputs have observed market data on all 61 dates; December has at least 159 same-day observations, and all 37 distinct preceding dates needed by the chart's seven-day history are covered. Market stress uses fixed frozen predictions and never selects a model. Masking Mondays changes the directly affected 1,393-row MAE to $104.99 and mean predictions by +$44.46; sparse context with one/five observations per date changes overall MAE by +$1.31/+$0.60. A one-day release delay changes overall MAE by -$20.36 and raises predictions by $28.47 on average. These metric shifts are sensitivity diagnostics, not valid alternate evaluations. Removing the column and context correctly fails. Masking every value invokes training fallback (MAE $102.66; mean prediction change +$80.68), which is not evidence for market-free deployment. A synthetic ±0.20 shock over seven dates moves affected predictions by $57.59 on average, max $228.25, and changes following lag-window predictions by $34.36 on average.

Daily contemporaneous index is a median of unlabeled same-day batch rows; the seven-day history excludes current/future dates. The PDF permits feature engineering and requires prediction for supplied validation rows but does not specify market publication time or explicitly authorize cross-row aggregation. Thus, the results are valid only under retrospective complete-batch availability. For a prospective quote before that date's index is observable, this frozen candidate is invalid. The fixed chart input alone omits market values; chart predictions require the supplied full unlabeled context. No inference API has been changed to conceal this assumption.

## Engineering verification and limits

- Independent scorer-side recomputation reproduced all five model metric rows, saved segment metrics, scenario deltas and bootstrap output from the single cached holdout read. Frozen blend prediction hash: `21d18a89d49f23d036c523206ff24c082fb44f52a29cf967325342acbc267772`; separate Jan–Aug refit reproduces all 9,523 values exactly (maximum difference zero).
- Full-context row/column reordering and batch-size checks, unknown category, absent optional weight, invalid coordinate/distance, duplicate ID, missing ID, empty batch, future-context perturbation and prediction finiteness are covered in tests. Explicit context remains invariant across chunk sizes within 1.82e-12; implicit context is batch dependent as quantified above.
- All 10 supplied original file checksums verified. No scorer or supplied input changed. The locked evaluation emits a non-fatal NumPy datetime deprecation warning in its market-coverage diagnostic; its 37-date result was independently verified. No statistical evaluation code was changed after the pre-label freeze.
- Known limitations include only one held-out time window, no unseen cities in this holdout, no confirmed market release contract, rare high-cost events, and no test of real production context delivery. The evaluation does not validate a prospective real-time pricing deployment.

Machine-readable evidence and the prioritized failure register are under `results/phase4/`.
