# Phase 2 — What drives freight prices?

## Evidence boundary and experimental design

The labeled analysis uses 38,477 loads from January through August 2025. The data reader establishes the chronological cutoff from a feature-only read, then loads targets only from the prefix ending on August 31. The 9,523 September–October loads and 12,000 November–December loads enter only schema, geography and covariate-shift checks. Phase 1 established that 317 labeled loads exceed $5/mile across January–October. This phase studies the 250 such loads in the selection period and preserves the remaining period for final internal evaluation.

Prices are expressed in dollars per load and RPM is the observed price divided by supplied distance in miles. The diagnostic fits use four expanding windows (January–April → May, January–May → June, January–June → July, January–July → August). Every error metric below uses raw, positive, unaltered evaluation rates on the 19,367 pooled future-month rows. No production model was fitted or serialized. The same four selection folds informed the follow-up hypotheses, so exploratory rankings have some selection optimism. September–October remains reserved for the eventual frozen configuration.

## 1. Mileage dominates, but a constant price per mile misses the economic structure

**Observation.** Pricing displays a consistent mileage discount and equipment premium. A two-term operational-cost/mileage approximation is useful, with important curvature at the short and long ends.

**Evidence.** Monthly Spearman correlations between distance and total price are 0.974–0.979. The corresponding correlations between distance and RPM are −0.772 to −0.740. Even within equipment type, short-haul RPM is elevated.

| Equipment | Median rate / RPM below 150 mi | Median rate / RPM at 2,200+ mi | Descriptive intercept | Descriptive slope |
|---|---:|---:|---:|---:|
| Dry Van | $321.01 / $2.75 | $4,634.86 / $1.82 | $221.54 | $1.776/mi |
| Flatbed | $328.65 / $3.00 | $5,017.91 / $1.96 | $240.39 | $1.918/mi |
| Reefer | $370.42 / $3.05 | $5,200.11 / $2.06 | $250.65 | $2.004/mi |

The last two columns are separate Huber fits of price on distance for each equipment group over January–August. Positive intercepts are compatible with an operational component such as handling or dispatch. Actual operating costs, margins and surcharges cannot be identified from these observations. In particular, extrapolation to zero miles is outside the observed range (minimum 70 miles).

A linear Dry Van fit predicts about $428 at the shortest band's median distance of 116.2 miles, compared with its observed median price of $321. The simple straight-line diagnostic overpredicts central-cohort loads under 150 miles by a median $106.01 on the future-month folds. Adding a square-root distance basis and equipment interactions to the same geographic market Huber diagnostic reduces this band's median signed error from +$94.11 to −$13.78 and pooled MAE from $120.60 to $111.50. The curvature improves MAE in each of the four months. Equipment-median RPM alone achieves $214.43 MAE, while the fixed-plus-mileage Huber formula achieves $170.35.

**Modelling implication.** Distance, a nonlinear mileage basis and equipment interactions deserve first-class treatment. Pricing is consistent with an additive dollar component plus a mileage-sensitive component and premiums. The reproducible exploratory formula is

```
price = equipment intercept
      + equipment-specific linear mileage term
      + equipment-specific sqrt-mileage term
      + weight and distance × weight terms
      + calendar adjustments to mileage
      + distance/equipment × daily market adjustments
      + origin/destination geography and geography × distance terms
      + residual
```

This is an empirical approximation. The intercept and square-root term together can capture mileage economies and case mix. Neither identifies a literal fixed cost. A small linear estimator with these terms has a justified role alongside gradient boosting.

**Proposed experiment.** Carry the curved economic OLS and Huber fits into Phase 3 as transparent benchmarks. Compare CatBoost and LightGBM on the same dates with raw distance, equipment, weight, date and coordinates. Test direct price versus a limited rate-per-mile or residual formulation if it provides measurable incremental benefit. Report short-, medium- and long-haul errors.

Evidence: [distance figure](results/phase2/figures/price_distance.png), [distance summaries](results/phase2/distance_economics.csv), [monthly cost coefficients](results/phase2/monthly_cost_coefficients.csv), [distance errors](results/phase2/diagnostic_distance_errors.csv).

## 2. Market information helps pricing, but its calibration changes with time

**Observation.** A large covariate shift is concentrated in the market index. Its daily component carries useful signal, though the price response and monthly level are unstable.

**Evidence.** The selection-period market median is 0.9329 in January, 1.3040 in May and 0.9823 in August. Dry Van's descriptive mileage slope rises from $1.6785 in January to $1.8596 in June, then falls to $1.7587 in August. June's market median (1.2751) is already below May's. This pattern supports a changing monthly price level beyond a simple one-variable market adjustment.

Within each selection month, fit the descriptive distance/equipment line and aggregate its residual RPM by day. Pearson association between daily median market and daily median residual RPM ranges from 0.366 (June) to 0.959 (July). The estimated association for a 0.1 increase in index ranges from $0.0166 to $0.0345 per mile. Each monthly calculation has only 28–31 days and uses fitted residuals for description. It is an association rather than a causal marginal-cost estimate. Within-day Spearman association after removing daily median deviations is much weaker, 0.048–0.077.

The out-of-time comparisons support the daily feature. Adding it to weight/calendar Huber reduces MAE from $160.85 to $130.58. After removing major load effects with the calendar-only diagnostic, Dry Van loads of 600–999 miles on days with index below 1.00 have median residual RPM $0.005 versus $0.121 on days at or above 1.15 (392 and 1,854 observations). Reefer residuals are −$0.006 and +$0.143 (207 and 813 observations). This suggests mileage and equipment may mediate market sensitivity.

The curved geographic Huber diagnostic improves from $148.53 without market to $111.50 with daily market on the pooled dates. August reverses the benefit, from $97.67 without market to $117.06 with market. Adding a linear time × distance trend yields $93.02 in August and $121.90 in June, but worsens July from $102.23 to $171.02. Pooled MAE also worsens to $119.06. Its pooled RMSE is slightly lower, and its average signed bias is nearer zero, showing why a single aggregate metric is insufficient. Adding the individual market deviation to the linear geographic market diagnostic changes pooled MAE by just $0.31 ($120.60 → $120.28).

Feature-only shift, relative to the 38,477 selection loads:

| Feature | Jan–Aug median | Sep–Oct median | Nov–Dec median | Jan–Aug to Nov–Dec Wasserstein | PSI |
|---|---:|---:|---:|---:|---:|
| Market index | 1.1200 | 0.9281 | 0.9229 | 0.1955 index units | 4.7229 |
| Distance | 954.8 mi | 945.8 mi | 953.6 mi | 7.09 mi | 0.0004 |
| Absolute weight | 31,472.5 lb | 31,622.5 lb | 31,332 lb | 109.43 lb | 0.0005 |
| Quote signal | 2.0536 | 2.0653 | 2.0512 | 0.0400 signal units | 0.0384 |

Wasserstein is the integral of the absolute difference in the empirical CDFs, in each feature's original units. The market shift is about 75% of its selection IQR, versus 0.65% of the distance IQR. PSI uses reference decile cut points with 0.5 count smoothing, excluding missing values. It is descriptive and sensitive to bins, especially when many incoming values occupy low bins. Missingness is assessed separately. Comparing the entire January–October feature distribution to November–December still shows substantial market shift (Wasserstein 0.1568, PSI 3.6028). Equipment shares scarcely change, with 56.77% Dry Van in January–August and 56.50% in November–December, while geographic marginal PSIs are below 0.004. The feature proxy for quote changes only modestly even though its historical target association changes dramatically.

**Modelling implication.** Market is a strong conditional candidate and the main distribution-shift risk. The appropriate availability assumption matters. Daily market medians in this analysis are calculated independently within each training/evaluation feature batch, with a training median fallback if a day has no observations. This simulates retrospective batch inference with contemporaneous unlabeled loads already available. A forward pricing decision made before other loads arrive would lack this information. The official fixed December CSV lacks market index, and its use would make the curve a retrospective market-conditioned scenario.

For December specifically, the development selection period contains 26 Lexington → Fort Wayne loads, including 17 Dry Van loads, and their supplied route distances range from 346.3 to 384.5 miles (median 361.45). Both coordinates are available. Observed absolute weights on the 17 matching Dry Van loads span 16,195–41,021 lb, placing the 360-mile, 32,000-lb scenario within observed support. All 31 December dates have observed validation market data, at least 159 nonmissing observations per date. Daily December medians range 0.82947–1.04549, inside the selection daily median range 0.80003–1.40080, although 12 days fall below its 10th percentile (0.90783). This supports feature coverage and documents the low-market regime. Chart quality and market-conditioned calibration still require evaluation in later authorized phases.

**Proposed experiment.** Compare market-free and daily-market versions on the same selection folds, including August and the spatial stress sets. If retaining market, use target-free date-level medians and the same median construction for the December inputs. Evaluate whether a conservative adjustment can improve consistency across months without tuning on the final holdout. Deprioritize the within-day deviation and unconditional linear time extrapolation. Do not prescribe a December curve before generating and inspecting actual predictions.

Evidence: [stability figure](results/phase2/figures/feature_stability.png), [monthly associations](results/phase2/monthly_associations.csv), [numeric shift](results/phase2/numeric_shift.csv), [market interactions](results/phase2/market_interactions.csv), [December coverage](results/phase2/summary.json).

### Quote signal is excluded

In the January–August selection period the raw quote/RPM Pearson correlation switches from +0.447 to +0.486 in January, February, March and June, to −0.472 to −0.459 in April, May and July. August is −0.014. Restricting the descriptive sample to RPM ≤ $5 recreates the much larger positive (0.837–0.905) and negative (−0.892 to −0.842) values in the earlier plan. Marginal feature similarity (final quote PSI 0.0384) offers no assurance of predictive-relationship stability. The nature of the signal in the unlabeled final period is unknown. Its historical reversals and absence from the fixed December inputs justify permanent exclusion. Any Phase 3 quote ablation is diagnostic only.

## 3. Geographic premiums transfer imperfectly, and route memorization is fragile

**Observation.** A repeatable geography effect survives adjustment for distance, equipment, weight, weekly calendar and market. Much of the evidence is compatible with shared origin/destination premiums. Specific directional lane differences have weaker stability.

**Evidence.** After estimating market-adjusted residual RPM out of time, the city-level median residual ranks repeat between May–June and July–August (Spearman 0.918 for pickups, 0.910 for deliveries). Origin and destination ranks within each half are also similar (0.901 and 0.929). Centering city medians within low-market days (<1.0) and high-market days (≥1.15), and requiring 20 observations in each regime per city/side, yields 59 supported cities on each side. Rank correlations are 0.909 and 0.911 and median absolute centered residual gaps are only $0.0117/mile for pickup and $0.0072/mile for delivery. These are observational comparisons with time and load-mix confounding, but support testing a stable geographic premium before more complex market-by-region interactions.

Across 879 opposite-direction lane pairs with at least four May–August evaluation loads per direction, the median absolute raw RPM difference is $0.077/mile and median absolute median-distance difference is 7.35 miles. After removing the major load effects, the median directional residual gap falls to $0.028/mile. Of 564 pairs with at least two observations in each direction in both halves, 57.4% preserve the sign of the directional residual gap (rank correlation 0.267 between halves). A small residual gap could reflect real imbalance, sampling variation or omitted load characteristics.

The coverage problem is concrete. January–August contains 3,999 observed directed routes and 10,324 lane/equipment combinations. Median support is three rows per combination, and 7,339 combinations have fewer than five rows (16,092 loads). 1,447 Nov–Dec loads (12.06%) contain an unseen endpoint. There are 1,474 rows on previously unobserved directed routes, including 27 whose two cities are already known, and 2,072 rows on unseen lane/equipment combinations (17.27%). Raw city and lane identifiers risk learning sparse local averages. The distance median is similar for final unseen-city and known-city loads, 950.7 versus 954.1 miles, but individual unseen cities vary substantially (San Diego affected-load median 2,047.8 miles, Knoxville 636.05).

| Unseen city | Closest known city in supplied coordinates | Straight-line miles | Affected final loads |
|---|---|---:|---:|
| Allentown | New York | 0.89 | 171 |
| Charlotte | Savannah | 86.23 | 176 |
| Chicago | Dayton | 78.90 | 179 |
| Jackson | New Orleans | 80.52 | 193 |
| Knoxville | Cincinnati | 74.76 | 170 |
| Laredo | Corpus Christi | 230.20 | 195 |
| Norfolk | Richmond | 83.68 | 172 |
| San Diego | Bakersfield | 89.27 | 191 |

Seven cities lie inside the convex hull of the supplied Jan–Aug coordinate pairs. Laredo is outside. Allentown's exceptionally small computed separation and the Phase 1 New Orleans–Shreveport anomaly reinforce the need to interpret coordinates as supplied spatial descriptors. Road distances should remain authoritative for mileage. Haversine/circuity features require safeguards and measured benefit.

The stress tests remove every Jan–July load involving any selected city on either side, then evaluate the entire feature-only August batch. The random eight-city set uses seed 42 and leaves 24,898 training rows with 1,226 held-city evaluation rows. All selected cities lie within the remaining hull, motivating a second deterministic feature-only extrapolation check. The original Jan–July hull has eight vertices (Albany, Boston, Green Bay, Los Angeles, Providence, Reno, San Francisco, Tampa). Removing loads involving these cities leaves 26,860 training rows and 933 held-city evaluation rows. All eight are outside the retained hull, with nearest distances of 51.7–432.6 miles.

| Aug held-city diagnostic MAE | Random interior (1,226 loads) | Peripheral (933 loads) |
|---|---:|---:|
| Equipment median RPM | $236.16 | $392.16 |
| Calendar/weight Huber | $103.09 | $158.79 |
| Geographic date Huber | $90.42 | $138.95 |
| Curved geographic date Huber | $78.79 | $122.49 |
| Curved geographic market Huber | $106.47 | $131.81 |
| Curved geographic market OLS | $87.79 | $129.08 |
| Curved geographic market + time trend Huber | $74.75 | $113.69 |
| Shallow market geography tree | $106.45 | $143.61 |

The paired market-free geographic improvement is meaningful on each stress sample. The samples differ in mileage, geographic support and extreme-target composition, so their absolute errors cannot be compared as a clean causal geography penalty. Interior held loads contain seven high-RPM and one low-RPM observations, peripheral held loads contain four and two. The remaining seen-city loads also have a different tail mix. The market variant can lose accuracy on August held cities, and geography with market can underperform market alone on the peripheral sample ($130.24 versus $126.36 for the simple Huber comparison). Extrapolation deserves explicit evaluation.

**Modelling implication.** Base geographic candidates on supplied continuous origin and destination coordinates and distance interactions. A symmetric average-coordinate representation is a strong simple option. With curved mileage and market, it achieves $111.48 MAE versus $111.50 for separate endpoints, with nearly identical stress results. The evidence for a detailed direction-by-route lookup or amplified regional market interaction is weak. Geography should generalize through features with measured stress performance.

**Proposed experiment.** Preserve both city stress sets in Phase 3. Compare the simple symmetric geography representation and distinct-endpoint tree features on identical rows. Avoid complex city/lane target encodings unless they improve both forward validation and withheld-city performance. Guard coordinate-derived ratios, and inspect the Laredo extrapolation case when producing predictions.

Evidence: [coverage figure](results/phase2/figures/geographic_coverage.png), [unseen cities](results/phase2/unseen_cities.csv), [route coverage](results/phase2/route_coverage.csv), [directional pairs](results/phase2/reverse_lane_residuals.csv), [city market regimes](results/phase2/city_market_regimes.csv), [interior stress](results/phase2/city_stress_metrics.csv), [peripheral stress](results/phase2/peripheral_stress_metrics.csv).

## 4. Rare tails dominate squared error, and deleting them has no experimental support

**Observation.** Extreme RPM values are dispersed across freight routes and contribute a disproportionate fraction of evaluation error. The available fields explain little of their severity.

**Evidence.** January–August has 250 RPM > $5 loads (0.650%) and 80 RPM < $0.50 loads (0.208%). A high-RPM load's median distance is 856.25 miles versus 955.20 miles in the central cohort. High-RPM incidence is 1.06% below 150 miles, 1.14% at 150–299 and 0.38% at 2,200+ miles. Nevertheless, 214 of the 250 (85.6%) are at least 300 miles. Incidence by equipment is 0.62% Dry Van, 0.74% Flatbed and 0.65% Reefer. The high group spans 244 distinct directed lanes. Its median observed price is $6,548.64, with median RPM $7.66.

Of the high observations, 177 have at least three central-RPM development peers on the same directed lane and equipment. Their median RPM relative to peer median is 3.44× (IQR 2.93–4.32). The same comparison for 58 of the low observations gives 0.21× (IQR 0.19–0.23). Peer ratios are computed only for high/low observations and central-load support counts exclude the load itself. It does not adjust every within-lane covariate. Only two high-RPM rows have negative weight, zero have missing weight and two have missing market index, similar in scale to the central-cohort rates. Neither equipment, route, invalid weight nor short distance alone identifies the extreme observations. Unrecorded urgency, accessorial charges, unusual loads or corrupt rates are all possible explanations. The supplied fields cannot distinguish these reliably.

| Target statistic | All selection loads | Excluding RPM > $5 | RPM in [$0.50, $5] |
|---|---:|---:|---:|
| Rows | 38,477 | 38,227 | 38,147 |
| Median RPM | 2.1412 | 2.1387 | 2.1395 |
| RPM SD | 0.5804 | 0.3054 | 0.2951 |
| Mean posted rate | $2,369.41 | $2,334.89 | $2,338.57 |

On May–August evaluation using the geographic market Huber diagnostic, the 128 high-RPM rows comprise 0.661% of 19,367 loads, 34.14% of absolute error and 89.01% of squared error. Their MAE is $6,230.33. The 46 low-RPM rows contribute a further 4.38% of absolute error and 3.72% of squared error. Central-cohort MAE is $74.80.

The direct loss sensitivity experiment is informative. With identical curved mileage, geography, market and calendar features, all-target Huber has pooled MAE $111.50 and RMSE $630.41. Fitting Huber only on training targets within [$0.50,$5] RPM gives MAE $111.61, RMSE $630.43, with evaluation rows unchanged. There is no measured improvement from deleting these observations. More surprisingly, all-target OLS gives MAE $107.97 and RMSE $628.46, with central MAE $62.15 versus $65.62 for Huber. Its pooled mean signed error is −$39.93 versus −$65.62. This is compatible with improved calibration in these months, rather than proof that squared loss is universally optimal.

**Modelling implication.** Use all labeled prices in the default production training workflow. The large raw RMSE is a property of the evaluation distribution. It warrants transparent tail reporting and comparison of robust and standard objectives. Arbitrary filtering could discard genuine expensive freight and offers no current validation benefit.

**Proposed experiment.** Compare the strongest direct-price OLS reference, Huber reference and a bounded set of L1/L2 tree losses. Keep evaluation targets intact. Track cohort-level MAE, RMSE, MAPE, sMAPE and median error so that success on typical freight can be distinguished from the performance of rare exceptional loads.

Evidence: [tail figure](results/phase2/figures/pricing_tails.png), [tail summary](results/phase2/tail_summary.csv), [pre/post filter](results/phase2/filter_sensitivity.csv), [errors by tail](results/phase2/diagnostic_tail_errors.csv).

## 5. Weight has a persistent price association; weekday adds a small stable signal

**Observation.** Load weight has an observable contribution after distance and equipment are controlled. Negative weight values are physically invalid, but their absolute magnitude behaves sufficiently plausibly for a simple correction to merit testing. Weekday patterns mainly overlap the market cycle.

**Evidence.** Within-month Spearman association between positive weight and residual RPM after the distance/equipment fit is positive in every selection month (0.447–0.506). In May–August OOF results from the unadjusted-weight cost formula, positive-weight median residual RPM increases from −$0.027/mile below 18,000 lb (955 loads) to +$0.134 above 42,000 lb (1,858 loads). Negative-weight bins broadly follow the same ordering after taking absolute values, albeit with just 5–35 observations per bin. Weight magnitudes in all periods are bounded between 5,000 and 47,500 lb. Exactly 946 of 38,242 observed selection weights are at the upper boundary (2.47%); 301 of 11,835 observed final weights also are (2.54%). This concentration suggests censoring or a data collection limit, without establishing the mechanism.

Adding weight magnitude and distance × weight with missing/negative flags changes the cost Huber MAE from $170.35 to $162.18. On the same 107 OOF negative-weight rows, it changes MAE from $307.52 to $290.35. On the 112 missing-weight rows it increases from $155.01 to $160.53. The latter subgroup is small, and individual exceptional prices can dominate. Missingness is more common at inference. From selection to final, missing weight rises from 0.611% to 1.375%, negative weight from 0.606% to 1.208%, and missing market from 0.782% to 2.075%.

In calendar diagnostics on May–August, the median daily market level on Thursdays is 1.364 versus 1.166 on Sundays. Median daily residual RPM before adding calendar to weight is $0.110 on Thursday versus $0.050 on Sunday, after the daily market model it is $0.026 versus $0.027. Weekday contributes modestly by itself (weight Huber MAE $162.18 → calendar Huber $160.85), with minor deterioration in June. The evidence supports weekly patterns more strongly than any extrapolated holiday pattern.

**Modelling implication.** Use absolute weight, training-only equipment median imputation and invalid/missing flags. Retain simple weekday features given their availability for December. Avoid high-complexity calendar indicators, or interpreting observed weight and market associations as causal price elasticity. Boundaries and corruption are data-quality signals whose effects should be judged on the actual future folds.

**Proposed experiment.** Compare the shared preprocessing on identical raw evaluation targets, inspect negative/missing subgroup performance, keep a lean weekday encoding and test tree ensembles against economic benchmarks. No holiday curve assumption is warranted from a single partial year.

Evidence: [weight residuals](results/phase2/weight_residuals.csv), [weight boundary counts](results/phase2/weight_boundaries.csv), [weight diagnostic errors](results/phase2/diagnostic_weight_errors.csv), [weekday residuals](results/phase2/weekday_residuals.csv), [category/missingness shift](results/phase2/category_shift.csv).

## Diagnostic experiment results

These are temporary statistical fits within the selection period. Huber uses a standardized feature matrix with epsilon 1.35, alpha 0.01 and a 1,000-iteration ceiling. OLS uses the same standardized design. The shallow black-box comparator uses histogram gradient boosting, absolute-error loss, 100 iterations, 15 maximum leaves, minimum leaf size 50 and fixed seed 42. No random validation or early stopping was used. The trimming diagnostic changes only fit rows (RPM between $0.50 and $5 in training), preserving the preprocessing fit and all evaluation rows.

| Formulation | May MAE | Jun MAE | Jul MAE | Aug MAE | Pooled MAE | Pooled RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Equipment median RPM | $190.72 | $217.21 | $209.59 | $241.11 | $214.43 | $658.75 |
| Fixed + mileage Huber | $174.97 | $220.91 | $152.06 | $133.66 | $170.35 | $647.02 |
| Weight Huber | $168.46 | $217.93 | $141.72 | $120.78 | $162.18 | $643.99 |
| Calendar Huber | $167.28 | $219.08 | $138.98 | $118.27 | $160.85 | $643.49 |
| Daily-market Huber | $112.32 | $154.98 | $123.12 | $132.60 | $130.58 | $634.11 |
| Geographic date Huber | $164.84 | $216.11 | $131.10 | $106.96 | $154.72 | $641.03 |
| Geographic market Huber | $99.78 | $146.42 | $111.90 | $125.11 | $120.60 | $631.55 |
| Geographic market OLS | $106.10 | $141.09 | $112.47 | $115.32 | $118.62 | $630.46 |
| Shallow histogram boosting | $97.54 | $149.17 | $105.90 | $117.08 | $117.21 | $632.30 |
| Curved geographic date Huber | $160.78 | $212.82 | $122.97 | $97.67 | $148.53 | $640.65 |
| Curved geographic market Huber | $89.03 | $138.57 | $102.23 | $117.06 | $111.50 | $630.41 |
| Curved geographic market OLS | $98.96 | $128.04 | $102.24 | $103.00 | $107.97 | $628.46 |
| Curved market symmetric Huber | $89.01 | $138.54 | $102.21 | $117.04 | $111.48 | $630.40 |
| Curved market trimmed Huber | $89.02 | $138.68 | $102.30 | $117.32 | $111.61 | $630.43 |
| Curved market + time trend Huber | $89.58 | $121.90 | $171.02 | $93.02 | $119.06 | $628.11 |
| Linear geographic + row market Huber | $99.56 | $145.96 | $111.48 | $124.95 | $120.28 | $631.38 |

The strongest pooled MAE diagnostic, curved market OLS, yielded MAPE 4.779%, sMAPE 3.965% and median AE $38.75. It beats the single shallow boosting benchmark on three of four monthly folds and outperforms it on both withheld-city samples. Its pooled MAE is roughly 49.6% lower than the equipment median RPM baseline. These comparisons justify carrying the economic model forward, while later CatBoost/LightGBM experiments may improve accuracy. There are no final internal holdout or final-validation metrics.

Evidence: [forward diagnostic figure](results/phase2/figures/forward_diagnostics.png), [complete raw-target metrics](results/phase2/diagnostic_metrics.csv). The prioritized next-phase choices are recorded in [DECISIONS.md](DECISIONS.md).

## Reproduction and limitations

Run from the repository root with `source phase-env.sh`, `python -W error::RuntimeWarning -m src.phase2_eda` and `python -W error::RuntimeWarning -m unittest discover -s tests -v`. The module writes 31 statistical CSVs, a measured fit/predict runtime CSV, one JSON summary with estimator configurations and five 220-dpi figures in `results/phase2/`. It persists no per-load diagnostic predictions, fitted models, final predictions or scorer chart. Automated tests independently reconstruct major summary and error values using standard-library CSV/math/statistics, independent CDF integration, sklearn metric functions, a separate fit path, geometry and source-to-artist checks. All evidence and derived figures remain local.

Final verification passed 16 automated tests, Ruff linting and Ruff formatting checks. A clean-output run took 14.79 seconds, and all 37 deterministic output files (31 CSVs, one JSON and five figures) reproduced byte-for-byte. The measured runtime CSV is intentionally excluded from that hash comparison. The [reproduction manifest](results/phase2_reproduction.json) lists SHA-256 hashes. All original assessment file checksums passed.

The selection months span one partial annual cycle, have substantial market drift, and include rare unexplained price extremes. The validation target, underlying physical transport cost, true uncorrupted measurements and actual time of market-index availability remain unknown. A single calendar year offers little basis for year-over-year seasonality or holiday generalization. The holdout has not been evaluated. Future model selection should weigh the per-month and geographic evidence rather than optimizing the pooled score alone.
