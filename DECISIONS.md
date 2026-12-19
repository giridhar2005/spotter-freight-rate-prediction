# Modelling decisions — end of Phase 3

## Phase 4.5 — inference contract and residual intelligence

The task explicitly requires scoring every supplied validation load and the fixed December chart; it does not prohibit feature-only aggregation across supplied unlabeled rows, but it gives no market release-time promise. For these offline assessment deliverables, use the full validation batch as a fixed, retrospective context: same-day median per date and strictly prior seven-calendar-day history, with the identical immutable date context for all partitions. December chart context comes from the unlabeled December rows in `validation.csv`. This interpretation is assessment-specific, not a prospective quote guarantee. The frozen market model must fail preflight if a requested date has no observed context; the full request must match its expected ID manifest. Unknown cities with valid coordinates are allowed and flagged, while absent/invalid coordinates fail. Out-of-training-hull locations are flagged for review; no city correction or gating is introduced.

The shallow OOF residual tree is diagnostic only. On 19,367 May–August OOF rows, distance is selected in all four month-specific trees; month and delivery longitude each appear in three; equipment appears in one; weight and lagged market never appear. Residual signs reverse across folds in similar distance groups. The evidence does not justify an automatic residual correction or frozen-model change. See PHASE45_FINDINGS.md and results/phase45/.

If future use requires price quotes before same-day market publication, the frozen model does not meet that contract. Any market-free change requires a new authorized development-period comparison; do not silently replace the frozen candidate.

## Frozen selection

Use the equal-weight economic blend `economic_blend` in [frozen_candidate.json](results/phase3/frozen_candidate.json). Its two components are:

- **Curved OLS with market lag and smooth spatial curvature.** Reuse the distance/equipment/weight/calendar decomposition, distinct endpoint coordinates, symmetric quadratic mileage-scaled geographic terms, contemporaneous daily market median and the strictly prior seven-day mean of daily market medians.
- **Curved Huber with recency weights.** Retain the Phase 2 curved market design and all original training targets, weighting more recent observations with a fixed 45-day exponential half-life. Its Huber loss and other settings are specified in the frozen JSON.

Both models learn weight imputation and city-coordinate lookup from training only. Average their positive-dollar predictions with fixed weights of 0.5 each. The blend scored $105.23 pooled May–August MAE, $59.37 typical-load MAE and $628.39 raw RMSE. The best single economic model scored $105.99, $60.19 and $627.81 respectively. Across eight historical held-city stress evaluations, weighted MAE was $112.85 for the blend, $116.67 for the single OLS and $114.11 for recent Huber. The OLS and Huber monthly errors and peripheral stress performance showed complementary behaviour. The simple equal weighting improves both pooled MAE and held-city performance with two inexpensive linear fits. No blend-weight search was performed.

### Selection evidence and rejected alternatives

- Phase 2 curved market OLS reproduced $107.97 MAE exactly to displayed precision. Adding lag alone yielded $107.61, spatial curvature alone $106.36, both $105.99. Spatial curvature can increase extrapolation error, which motivates the more conservative blend. On the blend, 128 high-RPM rows contribute 89.49% of raw squared error and 46 low-RPM rows contribute 3.77%. Raw RMSE is $628.39 and typical-load RMSE is $163.79. Typical-load MAE is $59.37.
- Best conventional CatBoost and LightGBM standalone market results were $120.40 (RPM L1) and $120.06 (log-rate L1), respectively. Direct-rate squared-loss trees were worse ($146.40 and $171.02 versus $124.56 and $120.28 for direct L1). The strongest market-free result was the LightGBM economic full-base residual direct model, $125.47. These scores retain every original evaluation target.
- Full economic baseline plus ML residual correction was investigated seriously: raw residual, RPM residual, log-relative residual, compact correction features, recency, forward-only residual labels and the matched stronger market/spatial formulation. The best full-base residual hybrid achieved $108.92 pooled MAE (CatBoost with recent base), compared with $105.99 for the strongest single economic model. The simpler fixed blend has better measured MAE and repeating geographic evidence.
- A physical-only economic first stage plus LightGBM direct residual correction scored $116.66 pooled MAE, with strong August held-city MAEs $77.90 interior and $117.40 peripheral. Its pooled held-city MAE across May–August stress masks was $123.15 versus $116.67 for the stronger single economic model. The initial candidate gate assigning this hybrid to unseen-city loads was rejected after that extended check. The frozen production configuration uses no city-based gating.
- A matched CatBoost RPM quote ablation scored $195.18 vs $120.40 with quote excluded. The diagnostic is excluded from the production model registry selection and the feature pipeline cannot access it. No trimming or target correction is applied.
- Every tree stops on the last calendar month within its outer training sample, with preprocessing independently fit on the inner prefix. It then refits all outer training rows at the chosen iteration count. RPM-space early stopping uses distance-weighted MAE, proportional to dollar MAE; log targets use log-space MAE. Outer model comparison always uses original dollar targets. Forward residual diagnostics use strictly earlier OLS fits for each correction-label month, with January as warmup. No measured benefit warrants selecting them.

### Market availability and remaining uncertainty

The frozen candidate is for retrospective batch inference where observed same-day market features are supplied. The date-level median is calculated using the current date only. The lagged feature uses the mean of available daily medians over the preceding seven calendar days, excludes the current day and all later days, and uses only training history or observed earlier context. Unit tests perturb future market values and confirm invariance of earlier features. A market-free model is available for a prospective setting where contemporaneous index data are unavailable, but its selection MAE is materially worse for this assessment.

The supplied feature-only final validation batch has market observations on every November–December date, including all seven days preceding the first fixed chart date. Both chart cities are known in training. For a chart prediction use the unlabeled feature batch as explicit market context and training-fitted city lookup. The fixed CSV fields retain their required values, and the derived market context follows the date. Document the retrospective batch assumption and assess the chart using the original scorer later.

Rare pricing tails remain unexplained, and the synthetic-coordinate anomalies and peripheral-city results show geographic extrapolation risk. The temporal folds and city stress tests were reused for exploratory selection, so the frozen September–October evaluation remains essential. The official accuracy metric is unspecified in the supplied files. No model score for that holdout or for final validation has been computed. All 59 configurations and seven extended-stress finalists replayed with exactly matching prediction values and metrics. The aggregate replay evidence is in results/phase3/reproduction.json.

### Next action

After explicit approval, fit the frozen two-component specification on January–August using `src.models.fit_frozen_candidate`, evaluate September–October once on raw dollar targets, report metrics and limitations without reselection, and proceed with the frozen configuration to the later authorized full development fit. The model comparison, fit metadata, stress history and reproduction evidence are in [results/phase3/](results/phase3/).

---

## Historical Phase 2 decisions

Decisions are based on the selection-period diagnostics in [PHASE2_FINDINGS.md](PHASE2_FINDINGS.md). The September–October model evaluation remains reserved.

## Priority 0 — engineering and validation invariants

- Preserve the official inputs and scorer, and use positive finite dollar predictions for both prescribed output contracts.
- Use May–August expanding-window folds, seed 42, fold-fitted preprocessing, and raw targets for primary MAE, RMSE, MAPE, sMAPE and median AE. Freeze the production configuration before evaluating September–October. No final validation labels exist in the supplied input.
- Exclude `quote_signal` from every production design and chart. Only a limited selection-fold diagnostic ablation may use it.
- Train the default model on all valid labeled rates. The one trimming experiment failed to improve error ($111.61 MAE versus $111.50 for all-target Huber). Continue to report the tail contribution explicitly.

## Priority 1 — early Phase 3 candidates

| Feature or formulation | Decision and evidence | Next test |
|---|---|---|
| Supplied mileage and equipment | Mandatory. Distance-price rank r ≥0.974; large short-haul RPM difference and equipment premiums throughout mileage bands. | Direct price models on distance and equipment; record distance-band errors. |
| Curved mileage economic benchmark | High priority. Adding the square-root basis lowers like-for-like market Huber MAE from $120.60 to $111.50. Curved OLS reaches $107.97 vs the shallow boosting comparator's $117.21. | Reuse the economic design for OLS and Huber benchmarks, compare with a small CatBoost/LightGBM set. Consider one target or residual formulation if justified. |
| Weight magnitude and validity flags | High priority. Positive-weight residual association in all eight months and $8.17 pooled MAE gain from the weight feature group. Missing and negative weights increase at inference. | Absolute weight, equipment median imputation from fold training, missing/negative flags, subgroup error checks. |
| Weekday | Retain a small encoding. Incremental MAE gain $1.33 and the field is available in the December scenario. | Compare in the shared pipeline when isolating market effects. |
| Geography | High priority. City residual rank persistence ≥0.910 and geographic date Huber improves paired interior/peripheral held-city MAE. | Use continuous coordinates and mileage interactions; test symmetric endpoint averages and distinct endpoints for trees. Evaluate both held-city stress sets. |
| Daily market index | Conditional high priority. Market variants improve pooled selection MAE substantially, but can worsen August and spatial extrapolation. Largest observed distribution shift. | Compare same-design market-free and date-level median market variants per month. Document same-day batch availability and December support. |

The label-independent stress sets are documented in `results/phase2/summary.json`. The seeded random set tests interior-city generalization. The eight original coordinate hull vertices test extrapolation. Use the same held-city masks across model comparisons, without treating absolute difference between stress cohorts as an unbiased estimate of a penalty.

## Priority 2 — limited follow-up if results warrant it

- Run the required CatBoost and LightGBM comparisons with one restrained, reproducible configuration each on the prior folds. Check objectives (L1/L2 or Huber where supported) using like-for-like features. The Phase 2 OLS result demonstrates the value of preserving a simple baseline even with heavy tails.
- Test an additional target formulation (RPM or residual around the economic model) on all raw evaluation targets if initial tree fits merit it. XGBoost and ensembling are optional within the remaining time.
- Assess whether the future-month market response is stable enough to use for batch inference. The fixed December chart route has coordinate and distance support, and all dates have unlabeled market coverage. Twelve December daily medians are below the selection 10th percentile. Market inclusion requires a documented retrospective batch assumption and empirical support across folds; the date-only model remains a required comparison.
- Inspect geographic errors for held-out peripheral and interior cities and the prospective Laredo case. If spatial representations fail, investigate a guarded and regularized regional representation with evidence.

## Deprioritized hypotheses

| Hypothesis | Evidence and decision |
|---|---|
| Constant RPM is sufficient | $214.43 pooled MAE and systematic short/long-haul behavior. Retain solely as a benchmark. |
| Literal fixed cost across every distance | Positive descriptive intercepts coexist with short-haul overprediction and improvement from curvature. Do not interpret the intercept as an observed operating cost. |
| Extreme observations should be deleted | Tails are dispersed across lanes and the trim experiment fails to improve raw validation. Keep the original targets by default. |
| Robust loss must beat squared loss | Curved untrimmed OLS achieves lower pooled MAE/RMSE than matched Huber. Keep objectives empirical. |
| Forecast with within-day quote or market details | Quote is forbidden and unstable. Market's within-day deviation improves linear model MAE by only $0.31 and is absent from the fixed chart. Deprioritize that deviation. |
| Strong unbounded chronological trend | The tested linear time × distance effect worsens July MAE by nearly $69 and pooled MAE by $7.57. Avoid extrapolating it blindly. |
| Raw lane memorization or detailed directional target encodings | Most lane/equipment cells have fewer than five loads, 17.27% of final loads have an unseen lane/equipment combination, and directional sign agreement is only 57.4%. No demonstrated advantage over the symmetric geographic representation. |
| Elaborate region × market interactions | Centered city premium rankings remain strongly correlated across low/high market regimes (about 0.91). Keep additive spatial adjustments initially. |
| Prespecified holiday price shape | One partial annual cycle supports some weekday variation. December prediction shape must emerge from validated inputs and models. |

## Remaining uncertainties

The official evaluation loss is unspecified, the true mechanism behind extreme rates and corrupted weights is unknown, and same-day market availability in a prospective pricing context is unspecified. The Phase 2 diagnostics use adaptive hypotheses on reused selection folds, so the final frozen holdout is essential. Peripheral stress demonstrates that geographic extrapolation may be harder. The observed coordinate anomalies also limit the interpretation of distances derived from coordinates.

## Historical Phase 2 handoff

After explicit Phase 3 approval, reuse `selection_folds`, fold-only preprocessing and both held-city definitions from Phase 2 to create a shared production-capable feature/validation path. Run bounded CatBoost and LightGBM model comparisons against the economic OLS/Huber and median-RPM references, with market-free and daily-market comparisons. Save per-fold metrics and grouped errors, perform the diagnostic quote ablation, decide the frozen model using only January–August, and commit a new checkpoint. Do not begin the final evaluation or final fit before the corresponding authorized phase.

## Phase 4 — frozen holdout and reliability

The frozen 50/50 blend was fit on January–August and evaluated once on September–October. Its holdout MAE is $139.69, RMSE $643.66 and typical-load MAE $93.56, compared with development values $105.23, $628.39 and $59.37. The recent Huber component performs better on the holdout (MAE $130.76); model selection remains frozen and no retuning followed this result. Paired 7/14-day bootstrap intervals and full failure analysis are in `PHASE4_FINDINGS.md` and `results/phase4/`.

The holdout establishes broad underprediction (89.6% of rows; bias -$113.09), a rare-event tail (67 rows above $5/mile contribute 86.56% of squared error), and greater long-haul dollar exposure. Flatbed typical-load error remains elevated after coarse matching. The holdout contains no unseen cities, so it cannot resolve the eight-city final-input risk.

**Market availability is conditional.** The frozen model uses same-day batch median information and strictly prior seven-calendar-day history. Supplied unlabeled data cover the required dates, but the assignment gives no release-time or aggregation guarantee. Implicit batch-derived context produces materially batch-dependent predictions. Retrospective complete-batch scoring is therefore conditional; prospective prediction before daily index publication is invalid for this candidate. Fixed chart inputs need explicit full unlabeled context. No production fallback or model change is authorized by this evaluation.

Failure register: `results/phase4/failure_register.csv`. Preserve original targets and report tails; do not clip or delete based on this holdout. No final predictions were generated.
