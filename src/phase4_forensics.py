"""Verify the saved once-only evaluation and examine confounding of key segments.

This module consumes the private holdout and reference predictions already
saved by the locked evaluator. It never opens the holdout labels anew, fits a
model, generates new predictions or participates in model selection.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    root_mean_squared_error,
)

from src.phase2_eda import DISTANCE_EDGES, DISTANCE_LABELS
from src.phase3_experiments import ROOT, read_selection
from src.phase4_evaluate import BLEND, CACHE, OUT, forensic_groups, paired_bootstrap


def standardized_comparison(data, dimension, categories, strata):
    """Descriptive common-support standardization, with no causal interpretation."""
    group = (
        data[data[dimension].isin(categories)]
        .groupby(strata + [dimension], observed=True)
        .agg(
            rows=("error", "size"),
            mae=("abs_error", "mean"),
            bias=("error", "mean"),
            mape=("ape", "mean"),
        )
        .reset_index()
    )
    wide = group.pivot(
        index=strata, columns=dimension, values=["rows", "mae", "bias", "mape"]
    )
    counts = wide["rows"].reindex(columns=categories)
    supported = counts.notna().all(axis=1) & counts.ge(5).all(axis=1)
    wide = wide.loc[supported]
    counts = counts.loc[supported]
    weights = counts.sum(axis=1) / counts.sum().sum()
    rows = []
    for category in categories:
        cohort = data[data[dimension].eq(category)]
        supported_rows = int(counts[category].sum())
        rows.append(
            {
                "comparison": dimension,
                "category": category,
                "typical_rows": len(cohort),
                "common_support_rows": supported_rows,
                "common_support_pct": 100 * supported_rows / len(cohort),
                "supported_cells": len(wide),
                "minimum_cell_rows_each": 5,
                "strata": " × ".join(strata),
                "unadjusted_typical_mae": cohort.abs_error.mean(),
                "standardized_typical_mae": (wide["mae"][category] * weights).sum(),
                "standardized_signed_bias": (wide["bias"][category] * weights).sum(),
                "standardized_mape_pct": (wide["mape"][category] * weights).sum(),
            }
        )
    return rows


def main():
    verification = json.loads((OUT / "verification.json").read_text())
    holdout = pd.read_csv(
        CACHE / "private_holdout.csv",
        parse_dates=["date"],
        float_precision="round_trip",
    )
    private = pd.read_csv(
        CACHE / "private_reference_predictions.csv", float_precision="round_trip"
    )
    assert private.load_id.equals(holdout.load_id)
    np.testing.assert_array_equal(private.actual, holdout.posted_rate)
    digest = hashlib.sha256(private[BLEND].to_numpy().tobytes()).hexdigest()
    assert digest == verification["primary_predictions_sha256"]
    train = read_selection(ROOT / "train-test.csv")
    predictions = {
        name: private[name].to_numpy()
        for name in private.columns
        if name not in ("load_id", "actual")
    }

    # Independently recalculate the headline metrics from the stored vectors.
    saved = pd.read_csv(OUT / "holdout_metrics.csv").set_index("model")
    actual = private.actual.to_numpy()
    for name, prediction in predictions.items():
        independently = [
            mean_absolute_error(actual, prediction),
            root_mean_squared_error(actual, prediction),
            median_absolute_error(actual, prediction),
            (prediction - actual).mean(),
            np.quantile(np.abs(prediction - actual), 0.90),
            np.quantile(np.abs(prediction - actual), 0.95),
        ]
        np.testing.assert_allclose(
            independently,
            saved.loc[
                name,
                ["mae", "rmse", "median_ae", "mean_signed_error", "p90_ae", "p95_ae"],
            ].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-8,
        )
    reproduced_ci = paired_bootstrap(
        actual, holdout.distance, holdout.date, predictions
    )
    pd.testing.assert_frame_equal(
        reproduced_ci, pd.read_csv(OUT / "bootstrap.csv"), check_dtype=False, rtol=1e-10
    )
    reproduced_segments, _ = forensic_groups(train, holdout, predictions[BLEND])
    pd.testing.assert_frame_equal(
        reproduced_segments,
        pd.read_csv(OUT / "segments.csv"),
        check_dtype=False,
        rtol=1e-10,
    )

    cutpoints = verification["cutpoints"]
    data = holdout.assign(error=predictions[BLEND] - actual)
    data["abs_error"] = data.error.abs()
    data["ape"] = 100 * data.abs_error / data.posted_rate
    data["signed_rpm_error"] = data.error / data.distance
    data["rpm"] = data.posted_rate / data.distance
    data["distance_band"] = pd.cut(
        data.distance, DISTANCE_EDGES, labels=DISTANCE_LABELS, right=False
    )
    data["month"] = data.date.dt.strftime("%Y-%m")
    data["boundary"] = np.where(
        data.pickup.isin(cutpoints["hull_vertex_cities"])
        | data.delivery.isin(cutpoints["hull_vertex_cities"]),
        "hull_vertex",
        "interior",
    )
    daily_market = data.groupby("date").market_index.median()
    data["daily_market"] = data.date.map(daily_market)
    data["market_regime"] = np.where(
        data.daily_market < cutpoints["daily_market_q10"], "below_p10", "p10_to_p90"
    )
    data["market_range"] = np.where(
        data.daily_market < cutpoints["daily_market_min"], "below_train_min", "in_range"
    )
    typical = data[data.rpm.between(0.5, 5)].copy()
    matched = []
    for dimension, categories, strata in (
        (
            "boundary",
            ["hull_vertex", "interior"],
            ["distance_band", "equipment", "month"],
        ),
        (
            "equipment",
            ["Dry Van", "Flatbed", "Reefer"],
            ["distance_band", "month", "market_regime"],
        ),
        (
            "market_regime",
            ["below_p10", "p10_to_p90"],
            ["distance_band", "equipment", "month"],
        ),
        (
            "market_range",
            ["below_train_min", "in_range"],
            ["distance_band", "equipment", "month"],
        ),
    ):
        matched.extend(standardized_comparison(typical, dimension, categories, strata))
    pd.DataFrame(matched).to_csv(OUT / "matched_typical_segments.csv", index=False)
    distance = (
        typical.groupby("distance_band", observed=True)
        .agg(
            rows=("error", "size"),
            typical_mae=("abs_error", "mean"),
            signed_bias=("error", "mean"),
            mape_pct=("ape", "mean"),
            median_signed_rpm_error=("signed_rpm_error", "median"),
            mean_signed_rpm_error=("signed_rpm_error", "mean"),
        )
        .reset_index()
    )
    distance.to_csv(OUT / "distance_typical_rpm_error.csv", index=False)
    daily = data.groupby("date").agg(
        rows=("error", "size"), bias=("error", "mean"), mae=("abs_error", "mean")
    )
    typical_daily = typical.groupby("date").agg(
        typical_rows=("error", "size"),
        typical_bias=("error", "mean"),
        typical_mae=("abs_error", "mean"),
        typical_signed_rpm_error=("signed_rpm_error", "median"),
    )
    daily.join(typical_daily).join(daily_market.rename("market_median")).to_csv(
        OUT / "daily_error.csv"
    )
    # The fixed chart is only audited for feature availability. No final predictions.
    final = pd.read_csv(
        ROOT / "validation.csv", usecols=["date", "market_index"], parse_dates=["date"]
    )
    prior_dates = pd.date_range("2025-11-24", "2025-12-30")
    assert final.groupby("date").market_index.count().reindex(prior_dates).gt(0).all()
    scenario = pd.read_csv(OUT / "market_scenarios.csv")
    np.testing.assert_allclose(
        scenario.mae - scenario.reference_mae, scenario.mae_change, atol=1e-10
    )
    summary = {
        "primary_prediction_hash_verified": digest,
        "independently_recomputed_model_metrics": len(predictions),
        "bootstrap_reproduced": True,
        "segment_metrics_reproduced": True,
        "typical_under_rows": int(typical.error.lt(0).sum()),
        "typical_days_negative_mean_bias": int(typical_daily.typical_bias.lt(0).sum()),
        "days_negative_mean_bias": int(daily.bias.lt(0).sum()),
        "long_distance_rows_ge1500": int(data.distance.ge(1500).sum()),
        "long_distance_mae": data.loc[data.distance.ge(1500), "abs_error"].mean(),
        "long_distance_bias": data.loc[data.distance.ge(1500), "error"].mean(),
        "long_distance_abs_error_share_pct": 100
        * data.loc[data.distance.ge(1500), "abs_error"].sum()
        / data.abs_error.sum(),
        "long_distance_sse_share_pct": 100
        * np.square(data.loc[data.distance.ge(1500), "error"]).sum()
        / np.square(data.error).sum(),
        "typical_daily_market_vs_signed_rpm_pearson": typical_daily.typical_signed_rpm_error.corr(
            daily_market
        ),
        "chart_prior_dates_feature_only_verified": len(prior_dates),
        "scenario_mae_deltas_recalculated": len(scenario),
        "label_source": "cached once-only holdout and reference predictions; no second target read or model evaluation",
    }
    (OUT / "forensic_verification.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Cached reference predictions, headline metrics, bootstrap intervals and forensic segments verified."
    )
    print(
        pd.DataFrame(matched)[
            [
                "comparison",
                "category",
                "common_support_pct",
                "unadjusted_typical_mae",
                "standardized_typical_mae",
                "standardized_signed_bias",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
