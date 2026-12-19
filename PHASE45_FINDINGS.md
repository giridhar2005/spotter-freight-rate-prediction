# Phase 4.5 — model intelligence and inference readiness

## Residual patterns from development OOF only

The analysis uses exactly 19,367 May–August out-of-fold rows from the frozen blend's two Phase 3 economic components. The targets end August 31. A depth-3 regression tree with minimum leaf support 300 fits `actual − prediction`; it is descriptive and not applied as a correction. The internal holdout remains unchanged.

The pooled OOF residual mean is +$50.01 (underprediction). Distance is selected in fold-specific trees in all four months. Month appears in three folds, endpoint longitude in three, midpoint longitude in two. Equipment appears in one fold, daily market in one, and weight, weight-validity flags, weekday and lagged market in none. Distance is a repeatable axis for residual structure, while the direction and thresholds change: May's >2,280-mile leaf averages -$104, June's >1,607-mile errors range from +$37 to +$423 by time/geography, July's >2,020-mile leaf is -$71 before a later +$186 leaf, and August's >952-mile leaves range +$67 to +$199. The changing signs make a fixed distance surcharge unsafe.

In the pooled tree, loads over 1,106 miles split by period. Early-fold errors from 1,106–2,243 miles average +$37, while the >2,243-mile leaf averages -$105. Later rows above 1,106 miles average +$83 when prior-seven-day index is at most 1.27 and +$194 above it. This is a candidate pattern, not evidence of a durable market interaction: the prior-market feature splits in only one of four month trees and temporal membership is closely aligned with the time thresholds. Latitude/longitude and equipment splits are also inconsistent across folds. The tree supports temporal recalibration investigation with future labels; it does not support adding a correction to this frozen model.

![Development OOF residual tree](results/phase45/oof_residual_tree.png)

Exact per-fold structures, leaf support/errors and feature counts are in `results/phase45/residual_tree_*.csv`; configuration and scope are in `residual_tree_summary.json`.

## Inference contract

The PDF requires using the supplied labeled development file, predicting every row in the 12,000-row validation file, and producing the fixed December chart. README says to run the scorer on those two outputs. Neither document prohibits deriving features from the unlabeled supplied inference batch. Neither expressly guarantees publication time or authorizes same-day aggregation. The distinction is operational:

- **Assessment batch:** defensible to score the complete supplied validation input as one retrospective/transductive batch, derive each date's median only from unlabeled rows on that date, and pass the same immutable context to every chunk. For December chart dates, derive the market context from December rows in the supplied unlabeled validation file. Preserve every required output row and document the assumption. No target is used for this context.
- **Prospective quote:** same-day market information cannot be assumed before publication. The frozen model is unsuitable for a quote-time contract lacking it. Its seven-day feature uses dates strictly before the quote date; no future date enters that lag. If deployment requires quote-time inference, obtain the availability guarantee or seek authorization to evaluate a market-free candidate using January–August folds before changing the frozen model.

Fixed-context inference is invariant to row order and partitioning within numerical tolerance. Phase 4's 9,523-row test measured max difference `1.82e-12` across explicit-context chunk sizes 1, 17 and 1,000; row/column reorder max was `9.09e-13`. Implicit batch context changes outputs materially (see `results/phase4/batch_consistency.csv`). `inference_preflight` checks the expected full ID manifest, explicit observed daily market coverage and transformed feature validity before scoring; it reports unseen cities and hull-extrapolation for review.

Feature-only geographic coverage audit found 8 unseen cities across 1,447 validation loads and 195/24,000 endpoint coordinates outside the Jan–August training-city convex hull. Valid supplied coordinates allow continuous-feature prediction, with out-of-hull points flagged. A new city without supplied coordinates or a training lookup fails explicitly. Geography status is a monitoring signal, not a basis for city memorization or a prediction correction.

The assessment interpretation above is the recommended strategy for the requested batch deliverables. It is a reasoned reading of the task, not an explicit real-time market-data contract. No final predictions were generated in this phase.

## Verification

All 38 tests pass, including expected-ID, missing-context, unknown-city coordinate, row-order and fixed-context partition checks. Ruff lint and repository-wide formatting pass after formatting the earlier `src/audit_data.py` style defects; this was formatting-only. All original assessment checksums pass. R/Rattle is not installed, so the optional audit was omitted. Full commands and commit are recorded in `CHECKPOINT.md`.
