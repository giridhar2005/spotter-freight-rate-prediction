"""Bounded statistical pricing experiments using the selection period only."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    CALENDAR,
    COST,
    CURVE,
    GEO,
    MARKET,
    ROW_MARKET,
    SYMMETRIC_GEO,
    TREND,
    WEIGHT,
    FreightFeatures,
)

SEED = 42
SELECTION_END = pd.Timestamp("2025-09-01")
# One fixed configuration per question. All Huber variants share a loss and optimizer.
FEATURES = {
    "fixed_distance_huber": COST,
    "weight_huber": COST + WEIGHT,
    "calendar_huber": COST + WEIGHT + CALENDAR,
    "day_market_huber": COST + WEIGHT + CALENDAR + MARKET,
    "geo_date_huber": COST + WEIGHT + CALENDAR + GEO,
    "geo_market_huber": COST + WEIGHT + CALENDAR + MARKET + GEO,
    "row_market_huber": COST + WEIGHT + CALENDAR + MARKET + GEO + ROW_MARKET,
    "geo_market_ols": COST + WEIGHT + CALENDAR + MARKET + GEO,
    "geo_market_tree": COST + WEIGHT + CALENDAR + MARKET + GEO,
    "curve_geo_date_huber": COST + WEIGHT + CALENDAR + GEO + CURVE,
    "curve_geo_market_huber": COST + WEIGHT + CALENDAR + MARKET + GEO + CURVE,
    "curve_market_trend_huber": COST + WEIGHT + CALENDAR + MARKET + GEO + CURVE + TREND,
    "curve_geo_market_ols": COST + WEIGHT + CALENDAR + MARKET + GEO + CURVE,
    "curve_market_trim_huber": COST + WEIGHT + CALENDAR + MARKET + GEO + CURVE,
    "curve_market_symmetric_huber": COST
    + WEIGHT
    + CALENDAR
    + MARKET
    + SYMMETRIC_GEO
    + CURVE,
}
MODEL_NAMES = ["equipment_rpm", *FEATURES]
HUBER_PARAMS = {"epsilon": 1.35, "alpha": 0.01, "max_iter": 1000, "tol": 1e-5}
TREE_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "learning_rate": 0.1,
    "early_stopping": False,
    "random_state": SEED,
}


def selection_folds(selection: pd.DataFrame):
    """May through August, with strictly earlier months in training."""
    if selection.date.max() >= SELECTION_END:
        raise ValueError("Target-dependent analysis must end before September.")
    for month in range(5, 9):
        start = pd.Timestamp(2025, month, 1)
        end = start + pd.offsets.MonthBegin(1)
        train = selection.loc[selection.date < start]
        validation = selection.loc[selection.date.between(start, end, inclusive="left")]
        if train.empty or validation.empty or train.date.max() >= validation.date.min():
            raise ValueError(f"Invalid temporal fold for {start:%Y-%m}")
        yield start.strftime("%Y-%m"), train, validation


def prepare_design(train: pd.DataFrame, evaluation: pd.DataFrame):
    """Use the same fitted feature path now available to production models."""
    pipeline = FreightFeatures(use_market=True).fit(train)
    return pipeline.transform(train), pipeline.transform(evaluation)


def fit_predict(name: str, train, evaluation, train_design, eval_design):
    if name == "equipment_rpm":
        rpm = train.posted_rate / train.distance
        medians = rpm.groupby(train.equipment).median()
        return (
            evaluation.distance * evaluation.equipment.map(medians).fillna(rpm.median())
        ).to_numpy()
    columns = FEATURES[name]
    if name == "geo_market_tree":
        estimator = HistGradientBoostingRegressor(**TREE_PARAMS)
    elif name.endswith("_ols"):
        estimator = make_pipeline(StandardScaler(), LinearRegression())
    else:
        estimator = make_pipeline(
            StandardScaler(),
            HuberRegressor(**HUBER_PARAMS),
        )
    # A single fixed trimming sensitivity, strictly on training targets.
    # The fold's preprocessing is identical across objective comparisons.
    if name == "curve_market_trim_huber":
        keep = (train.posted_rate / train.distance).between(0.5, 5)
        estimator.fit(train_design.loc[keep, columns], train.loc[keep, "posted_rate"])
    else:
        estimator.fit(train_design[columns], train.posted_rate)
    return estimator.predict(eval_design[columns])


def error_metrics(actual, prediction):
    actual, prediction = np.asarray(actual), np.asarray(prediction)
    error = prediction - actual
    absolute = np.abs(error)
    return {
        "rows": len(actual),
        "mae": absolute.mean(),
        "rmse": np.sqrt(np.mean(error**2)),
        "mape_pct": 100 * np.mean(absolute / actual),
        "smape_pct": 200 * np.mean(absolute / (np.abs(actual) + np.abs(prediction))),
        "median_ae": np.median(absolute),
        "mean_signed_error": error.mean(),
        "nonpositive_predictions": int((prediction <= 0).sum()),
    }


def temporal_experiments(selection: pd.DataFrame):
    """Return only aggregate metrics for persistence; keep OOF predictions in memory."""
    scores, predictions = [], []
    for fold, train, evaluation in selection_folds(selection):
        x_train, x_eval = prepare_design(train, evaluation)
        actual = evaluation.posted_rate.to_numpy()
        output = evaluation.copy()
        output["fold"] = fold
        for name in MODEL_NAMES:
            started = perf_counter()
            pred = fit_predict(name, train, evaluation, x_train, x_eval)
            elapsed = perf_counter() - started
            if not np.isfinite(pred).all():
                raise ValueError(f"Non-finite diagnostic predictions: {name}, {fold}")
            fit_rows = (
                int(train.rpm.between(0.5, 5).sum())
                if name == "curve_market_trim_huber"
                else len(train)
            )
            scores.append(
                {
                    "fold": fold,
                    "model": name,
                    "train_rows": len(train),
                    "fit_rows": fit_rows,
                    "fit_predict_seconds": elapsed,
                    **error_metrics(actual, pred),
                }
            )
            output[name] = pred
        predictions.append(output)
        print(
            f"Finished diagnostic fold {fold} ({len(train):,} train, {len(evaluation):,} eval)",
            flush=True,
        )
    oof = pd.concat(predictions, ignore_index=True)
    for name in MODEL_NAMES:
        scores.append(
            {
                "fold": "pooled",
                "model": name,
                "train_rows": None,
                "fit_rows": None,
                "fit_predict_seconds": None,
                **error_metrics(oof.posted_rate, oof[name]),
            }
        )
    return pd.DataFrame(scores), oof


def city_stress(selection: pd.DataFrame, held_cities: list[str] | None = None):
    """Hold eight Jan–July cities out on both sides and evaluate the August batch."""
    _, train, evaluation = list(selection_folds(selection))[-1]
    candidates = sorted(set(train.pickup) | set(train.delivery))
    chosen = (
        sorted(held_cities)
        if held_cities is not None
        else sorted(
            np.random.default_rng(SEED).choice(candidates, 8, replace=False).tolist()
        )
    )
    if len(set(chosen)) != 8 or not set(chosen).issubset(candidates):
        raise ValueError("Stress test requires eight distinct development cities.")
    train = train.loc[~(train.pickup.isin(chosen) | train.delivery.isin(chosen))]
    assert not (set(chosen) & (set(train.pickup) | set(train.delivery)))
    unseen = evaluation.pickup.isin(chosen) | evaluation.delivery.isin(chosen)
    x_train, x_eval = prepare_design(train, evaluation)
    scores = []
    for name in (
        "equipment_rpm",
        "calendar_huber",
        "day_market_huber",
        "geo_date_huber",
        "geo_market_huber",
        "geo_market_tree",
        "curve_geo_date_huber",
        "curve_geo_market_huber",
        "curve_market_trend_huber",
        "curve_market_symmetric_huber",
        "curve_geo_market_ols",
    ):
        started = perf_counter()
        pred = fit_predict(name, train, evaluation, x_train, x_eval)
        elapsed = perf_counter() - started
        for label, mask in (("held_city", unseen), ("seen_city", ~unseen)):
            scores.append(
                {
                    "model": name,
                    "subset": label,
                    "train_rows": len(train),
                    "fit_predict_seconds": elapsed,
                    "distance_median": evaluation.loc[mask, "distance"].median(),
                    "high_rpm_rows": int(evaluation.loc[mask, "rpm"].gt(5).sum()),
                    "low_rpm_rows": int(evaluation.loc[mask, "rpm"].lt(0.5).sum()),
                    **error_metrics(
                        evaluation.loc[mask, "posted_rate"], pred[mask.to_numpy()]
                    ),
                }
            )
    return pd.DataFrame(scores), {
        "held_cities": chosen,
        "train_rows": len(train),
        "held_city_eval_rows": int(unseen.sum()),
        "seen_city_eval_rows": int((~unseen).sum()),
        "both_held_city_eval_rows": int(
            (evaluation.pickup.isin(chosen) & evaluation.delivery.isin(chosen)).sum()
        ),
    }


def robust_distance_fit(group: pd.DataFrame) -> tuple[float, float]:
    """Descriptive robust line. Return intercept dollars and slope dollars/mile."""
    distance = group.distance.to_numpy()[:, None] / 1000
    estimator = make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))
    estimator.fit(distance, group.posted_rate)
    # Predict at 0 and 1000 miles to undo scaling for interpretability.
    intercept, at_1000 = estimator.predict(np.array([[0.0], [1.0]]))
    return float(intercept), float((at_1000 - intercept) / 1000)
