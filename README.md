# Freight price prediction

## Problem

This project estimates a freight price in dollars per load from shipment and market information. It returns predictions for 12,000 validation loads and the supplied 31-day December route chart.

## Discoveries

- **Mileage:** Dry Van median rate is $2.75/mile below 150 miles and $1.82/mile above 2,200 miles. Curvature moved the central short-haul cohort's median signed error from +$94.11 to -$13.78 in the same diagnostic. [Distance evidence](results/phase2/figures/price_distance.png) · [Error table](results/phase2/diagnostic_distance_errors.csv)
- **Unstable signal:** `quote_signal` correlation with rate per mile was +0.447 in January, -0.472 in April and near zero in August. It is excluded from production. [Monthly associations](results/phase2/monthly_associations.csv)
- **Market shift:** The shipment-row market-index median fell from 1.1200 in January–August to 0.9229 in November–December (Wasserstein 0.1955; PSI 4.72). Same-day model context therefore depends on the complete unlabeled batch. [Shift results](results/phase2/numeric_shift.csv)
- **New geography:** 8 cities absent from training affect 1,447 final loads. September–October has no unseen-city loads, so their final accuracy is unknown. [Geographic stress](results/phase3/geographic_history_summary.csv)
- **Rare extremes:** Loads below $0.50/mile or above $5/mile are 0.86% of January–August data. A chronological warning model did not consistently beat distance alone; 67 high-RPM holdout loads produce 86.56% of squared error. [Deployment audit](DEPLOYMENT_AUDIT.md)

## Approach

```mermaid
flowchart LR
    A["Final fit<br/>48,000 labels · Jan–Oct"] --> B["Shared fold-fitted features<br/>mileage · equipment · weight<br/>coordinates · calendar · market"]
    B --> C["Economic OLS<br/>market lag + spatial terms"]
    B --> D["Recency-weighted Huber<br/>45-day half-life"]
    C --> E["Fixed 50/50 average"]
    D --> E
    E --> F["Validation predictions<br/>+ December chart"]
    classDef data fill:#ffffff,stroke:#596367,color:#202629
    classDef features fill:#f2f4f3,stroke:#596367,color:#202629
    classDef component fill:#ffffff,stroke:#596367,color:#202629
    classDef blend fill:#e5efed,stroke:#176b66,color:#202629
    class A,F data
    class B features
    class C,D component
    class E blend
```

Across 59 registered configurations, the blend beat the best single economic fit on development MAE ($105.23 vs $105.99) and held-city stress ($112.85 vs $116.67). Best standalone CatBoost/LightGBM MAEs were $120.40/$120.06; the strongest tested ML residual correction scored $108.92. The equal weights were fixed without a blend search. [Frozen configuration](results/phase3/frozen_candidate.json) · [Full comparison](results/phase3/comparison.csv)

## Results

The development folds informed selection; the September–October holdout was opened once after freezing the candidate.

| Evaluation | Rows | MAE | RMSE | Typical-load MAE |
| --- | ---: | ---: | ---: | ---: |
| Expanding windows, May–August | 19,367 | $105.23 | $628.39 | $59.37 |
| Frozen September–October holdout | 9,523 | $139.69 | $643.66 | $93.56 |

The holdout baseline is equipment-specific median RPM multiplied by distance. Blend-minus-baseline MAE is -$89.40 (paired seven-day date-block 95% interval: -$103.75 to -$72.62). The single Huber component did better on the holdout ($130.76 MAE); the selected blend was not changed.

![Holdout MAE: equipment median RPM reference $229.10; economic blend $139.69; same 9,523 rows.](results/phase6/holdout_mae_comparison.svg)

Holdout mean bias is -$113.09 (prediction minus observed price), with negative daily bias on all 61 dates. The generator produced 12,000 ordered predictions and 31 December values; its recorded end-to-end runtime was 0.89 s. Repeated generation reproduced both prediction-file hashes, and the preflight passed 42 tests. **Hidden-test accuracy is unknown.** The official scorer validates format and draws the December chart; it does not score prediction accuracy.

## Distinctive contribution

Temporal folds, a frozen later holdout, city-exclusion stress, monthly feature falsification and historical deployment replay exposed concrete reliability limits without claiming causal explanations. This evidence helped favor a small economic blend over more complex candidates and identified missing market timing and exceptional-load context.

## Reproduce

Use Python 3.12 and `uv`. Supply the four original shipment files at the repository root; they are not committed.

```sh
if [ ! -x .venv/bin/python ]; then uv venv --python 3.12 .venv; fi
uv pip sync --python .venv/bin/python requirements-lock.txt
source phase-env.sh
python -W error::RuntimeWarning -m src.generate_predictions
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv
bash scripts/submission_preflight.sh
```

The frozen final fit uses all 48,000 January–October labels. Same-day medians come from the complete unlabeled 12,000-row validation batch; the seven-day feature uses only earlier dates. This retrospective contract is not a live quote-time guarantee. Full preflight and assessment inference need the local shipment files; preflight also verifies every original file listed in [`supplied-files.sha256`](supplied-files.sha256). None of the shipment tables or the official assessment PDF are committed.

**Artifacts:** [Technical report](reports/spotter_freight_rate_report.pdf) · [December chart](scorer_results/candidate_december.png) · [Validation predictions](outputs/validation_predictions.csv) · [December predictions](outputs/december_chart_inputs.csv) · [Prediction hashes](results/phase5/prediction_summary.json) · [Replay verification](results/phase7/reproduction_verification.json) · [Holdout metrics](results/phase4/holdout_metrics.csv) · [Failure register](results/phase4/failure_register.csv) · [Historical audit results](results/phase475/experimental_results.csv) · [Decision record](DECISIONS.md) · [Original assessment README, preserved byte-for-byte](assessment-original/readme.md).

Production inference starts at `src.generate_predictions` and shares `src.features` and `src.models`; `src.phase4_evaluate` supplies the frozen configuration and `src.phase45_readiness` supplies inference checks. The other phase 2, 3, 4 and 4.75 entry points are research and evaluation. Tests are in `tests/`. Rebuild the report and README comparison figure with `python -W error::RuntimeWarning -m scripts.build_report`.

## Explain a price

The frozen blend is additive in dollars apart from its explicitly accounted-for output floor. Each fitted estimator contributes its reference intercept and standardized feature terms, grouped as distance/equipment, weight, calendar, market, and geography. A separate adjustment accounts for the positive-price floor on each component; all terms reconcile with the weighted prediction. Interactions belong to the group of their contextual feature, and the reference is the prediction at the fit-time mean of the engineered design—not a fixed trucking cost. These are model associations, not causal effects.

With the local assessment files and environment already set up:

```sh
python -m src.explain TE-000001
```

The command uses the full unlabeled market context, refits the frozen configuration, and checks the explained rate against the submitted CSV. It does not modify submission files. [Explanation source](src/explain.py)

[Public verification workflow](.github/workflows/verification.yml) runs lint, formatting, synthetic frozen-model fit/prediction and explanation checks, and verifies both submission CSVs with the original scorer's validators and recorded hashes. No private shipment data or credentials are needed. Run the same public tests locally with:

```sh
python -m unittest discover -s tests -p 'test_explain*.py' -v
```

## Limitations

- Holdout errors are higher than development errors and systematically underpriced; no holdout-driven correction was made.
- Rare exceptional prices dominate RMSE and available inputs do not provide a dependable warning.
- The eight unseen cities have no holdout examples.
- Same-day market context assumes the complete batch; partial batches may change predictions.
- Final hidden accuracy is unknown. No hidden labels were accessed.
