"""One-shot frozen holdout evaluation and diagnostic perturbations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay

from src.audit_data import city_coordinates, haversine
from src.models import fit_frozen_candidate, fit_model
from src.phase2_eda import DISTANCE_EDGES, DISTANCE_LABELS
from src.phase2_experiments import selection_folds
from src.phase3_experiments import REGISTRY, ROOT, read_selection, score_rows

OUT = ROOT / "results" / "phase4"
CACHE = ROOT / ".cache" / "phase4"
FROZEN = ROOT / "results" / "phase3" / "frozen_candidate.json"
EXPECTED_FROZEN_SHA = "f29e5e86f02bac93db1f8f1ae8fdd6c31f61c5f105899ae4ad50f5fcc674c30b"
BLEND = "economic_blend"
BASELINES = ("median_rpm", "economic_ols_market")
SEED = 42
BOOTSTRAP_REPS = 5000
BLOCK_LENGTHS = (7, 14)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def assert_frozen():
    if file_sha(FROZEN) != EXPECTED_FROZEN_SHA:
        raise ValueError(
            "Frozen configuration differs from committed Phase 3 selection."
        )


def preflight():
    """Prove valid-input equivalence before loading any Sep–Oct target."""
    assert_frozen()
    if (CACHE / "opened.json").exists() or (OUT / "holdout_metrics.csv").exists():
        raise ValueError("The independent holdout has already been opened.")
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    train = read_selection(ROOT / "train-test.csv")
    payload = json.loads(FROZEN.read_text())
    names = [spec["name"] for spec in payload["components"]]
    replay = Path((ROOT / ".cache/phase3/replay_path").read_text().strip())
    expected = pd.read_csv(
        replay / "private_oof.csv",
        usecols=["split", "load_id", *names],
        float_precision="round_trip",
    ).set_index(["split", "load_id"])
    max_delta, count = 0.0, 0
    for fold, fit, evaluation in selection_folds(train):
        fitted = fit_frozen_candidate(fit, FROZEN)
        features = evaluation.drop(columns="posted_rate")
        context = features[["load_id", "date", "market_index"]]
        stored = expected.loc[fold].loc[features.load_id]
        for component in fitted.components:
            prediction = component.predict(features, market_context=context)
            previous = stored[component.spec.name].to_numpy()
            np.testing.assert_allclose(prediction, previous, rtol=1e-10, atol=1e-7)
            max_delta = max(max_delta, float(np.abs(prediction - previous).max()))
            count += len(prediction)
        np.testing.assert_allclose(
            fitted.predict(features, market_context=context),
            stored[names].to_numpy().mean(axis=1),
            rtol=1e-10,
            atol=1e-7,
        )
    protocol = {
        "frozen_sha256": EXPECTED_FROZEN_SHA,
        "committed_selection": "74dca3c",
        "feature_code_sha256": file_sha(ROOT / "src/features.py"),
        "model_code_sha256": file_sha(ROOT / "src/models.py"),
        "evaluation_code_sha256": file_sha(Path(__file__)),
        "train_period": ["2025-01-01", "2025-08-31"],
        "train_rows": len(train),
        "holdout_period": ["2025-09-01", "2025-10-31"],
        "holdout_rows": 9523,
        "comparison": [BLEND, *names, *BASELINES],
        "metrics": [
            "MAE",
            "RMSE",
            "MAPE",
            "sMAPE",
            "median absolute error",
            "signed bias",
            "P90/P95 absolute error",
            "typical-load MAE/RMSE",
            "tail error contributions",
        ],
        "typical_rpm": [0.5, 5],
        "bootstrap": {
            "seed": SEED,
            "replicates": BOOTSTRAP_REPS,
            "circular_calendar_day_blocks": list(BLOCK_LENGTHS),
            "interval": "paired percentile 95%",
        },
        "groups": {
            "market": "training daily median 10th/90th percentile; ±0.10 daily change",
            "routes": "directed, reverse and equipment-route membership from Jan–Aug",
            "coordinates": "training unique-city hull vertices, interior/outside; supplied distance / haversine >2",
            "distance_miles": DISTANCE_LABELS,
            "exceptional": "RPM <0.5/>5; training posted-rate P99",
        },
        "scenarios": {
            "weekly_missing": "mask all same-day observations on Mondays",
            "delayed_one_day": "at each date only earlier observed days and current-day missing placeholders",
            "sparse": "first 1 or 5 nonmissing observations per date sorted by ID",
            "shock": "±0.20 index units on Sep 15–21; include following seven-day lag window",
            "all_missing": "mask all holdout market observations; use existing training fallback",
            "removed": "omit market column and context; require explicit failure",
            "batch": "fixed full observed context versus implicit subset context; 17, 1000, and singleton sample",
        },
        "preflight": {
            "holdout_labels_read": False,
            "component_values_compared": count,
            "maximum_development_prediction_difference": max_delta,
            "input_validation": "malformed-input guards only; valid selection-fold predictions rechecked",
        },
    }
    write_json(OUT / "protocol.json", protocol)
    print(
        f"Frozen protocol recorded. Pre-label component predictions checked: {count:,}; max difference {max_delta:.3g}."
    )


def metrics(actual, prediction, distance):
    actual, prediction, distance = map(np.asarray, (actual, prediction, distance))
    if len(actual) == 0:
        return {"rows": 0}
    result = score_rows(actual, prediction, distance)
    errors = prediction - actual
    absolute = np.abs(errors)
    result.update(
        {
            "p90_ae": float(np.quantile(absolute, 0.9)),
            "p95_ae": float(np.quantile(absolute, 0.95)),
            "median_signed_error": float(np.median(errors)),
            "over_rows": int((errors > 0).sum()),
            "under_rows": int((errors < 0).sum()),
            "absolute_error_sum": float(absolute.sum()),
            "squared_error_sum": float(np.square(errors).sum()),
        }
    )
    return result


def load_holdout_once(train: pd.DataFrame):
    if (CACHE / "opened.json").exists() or (OUT / "holdout_metrics.csv").exists():
        raise ValueError(
            "Holdout already opened; automatic repeat evaluation is prohibited."
        )
    with (CACHE / "opened.json").open("x") as file:
        json.dump(
            {"status": "opening once", "frozen_sha256": EXPECTED_FROZEN_SHA}, file
        )
    holdout = pd.read_csv(
        ROOT / "train-test.csv",
        skiprows=range(1, len(train) + 1),
        nrows=9523,
        parse_dates=["date"],
    )
    if (
        len(holdout) != 9523
        or holdout.date.min() != pd.Timestamp("2025-09-01")
        or holdout.date.max() != pd.Timestamp("2025-10-31")
        or not holdout.load_id.is_unique
        or not set(train.load_id).isdisjoint(holdout.load_id)
    ):
        raise ValueError("Holdout partition differs from the frozen protocol.")
    if not np.isfinite(holdout.posted_rate).all() or holdout.posted_rate.le(0).any():
        raise ValueError("Unexpected invalid holdout labels.")
    return holdout


def paired_bootstrap(
    actual,
    distance,
    dates,
    predictions,
    *,
    reps=BOOTSTRAP_REPS,
    block_lengths=BLOCK_LENGTHS,
):
    """Paired circular moving-block resampling of complete calendar days."""
    actual, distance = np.asarray(actual), np.asarray(distance)
    dates = pd.to_datetime(dates).dt.normalize()
    unique = np.sort(dates.unique())
    if len(unique) < max(block_lengths) or len(unique) != len(
        pd.date_range(unique[0], unique[-1])
    ):
        raise ValueError("Time-aware bootstrap requires the complete daily period.")
    code = pd.Categorical(dates, categories=unique, ordered=True).codes
    typical = (actual / distance >= 0.5) & (actual / distance <= 5)
    n_day = np.bincount(code, minlength=len(unique))
    n_typ = np.bincount(code, weights=typical.astype(float), minlength=len(unique))
    daily = {}
    for name, prediction in predictions.items():
        err = np.asarray(prediction) - actual
        daily[name] = np.column_stack(
            [
                np.bincount(code, weights=np.abs(err), minlength=len(unique)),
                np.bincount(code, weights=err**2, minlength=len(unique)),
                np.bincount(code, weights=np.abs(err) * typical, minlength=len(unique)),
                np.bincount(code, weights=err, minlength=len(unique)),
            ]
        )
    labels = ("mae", "rmse", "typical_mae", "signed_bias")
    rows = []
    for length in block_lengths:
        rng = np.random.default_rng(SEED)
        starts = rng.integers(
            0, len(unique), size=(reps, int(np.ceil(len(unique) / length)))
        )
        indices = ((starts[..., None] + np.arange(length)) % len(unique)).reshape(
            reps, -1
        )[:, : len(unique)]
        count = n_day[indices].sum(axis=1)
        typical_count = n_typ[indices].sum(axis=1)
        estimates, point = {}, {}
        for name, sums in daily.items():
            sampled = sums[indices].sum(axis=1)
            estimates[name] = np.column_stack(
                [
                    sampled[:, 0] / count,
                    np.sqrt(sampled[:, 1] / count),
                    sampled[:, 2] / typical_count,
                    sampled[:, 3] / count,
                ]
            )
            full = sums.sum(axis=0)
            point[name] = [
                full[0] / n_day.sum(),
                np.sqrt(full[1] / n_day.sum()),
                full[2] / n_typ.sum(),
                full[3] / n_day.sum(),
            ]
        for comparison in (
            "estimate",
            *[name for name in predictions if name != BLEND],
        ):
            values = (
                estimates[BLEND]
                if comparison == "estimate"
                else estimates[BLEND] - estimates[comparison]
            )
            center = (
                point[BLEND]
                if comparison == "estimate"
                else np.array(point[BLEND]) - point[comparison]
            )
            for j, label in enumerate(labels):
                lo, hi = np.quantile(values[:, j], [0.025, 0.975])
                rows.append(
                    {
                        "block_days": length,
                        "replicates": reps,
                        "comparison": comparison,
                        "metric": label,
                        "point": center[j],
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "fraction_below_zero": float(np.mean(values[:, j] < 0))
                        if comparison != "estimate"
                        else None,
                    }
                )
    return pd.DataFrame(rows)


def forensic_groups(train, holdout, prediction):
    actual = holdout.posted_rate.to_numpy()
    distance = holdout.distance.to_numpy()
    error = prediction - actual
    rpm = actual / distance
    groups = []

    def add(dimension, category, mask):
        mask = np.asarray(mask, dtype=bool)
        result = metrics(actual[mask], prediction[mask], distance[mask])
        n = int(mask.sum())
        groups.append(
            {
                "dimension": dimension,
                "category": category,
                "share_pct": 100 * n / len(actual),
                "absolute_error_share_pct": 100
                * np.abs(error[mask]).sum()
                / np.abs(error).sum(),
                "squared_error_share_pct": 100
                * np.square(error[mask]).sum()
                / np.square(error).sum(),
                **result,
            }
        )

    def binary(dimension, mask):
        add(dimension, "yes", mask)
        add(dimension, "no", ~np.asarray(mask, dtype=bool))

    known = set(train.pickup) | set(train.delivery)
    unseen = ~holdout.pickup.isin(known) | ~holdout.delivery.isin(known)
    binary("unseen_city", unseen)
    lanes = set(zip(train.pickup, train.delivery))
    equipment_lanes = set(zip(train.pickup, train.delivery, train.equipment))
    direct = np.array(
        [(p, d) in lanes for p, d in zip(holdout.pickup, holdout.delivery)]
    )
    reverse = np.array(
        [(d, p) in lanes for p, d in zip(holdout.pickup, holdout.delivery)]
    )
    add("route_coverage", "seen_directed", direct)
    add("route_coverage", "unseen_directed_reverse_seen", ~direct & reverse)
    add("route_coverage", "both_directions_unseen", ~direct & ~reverse)
    binary(
        "unseen_equipment_route",
        np.array(
            [
                (p, d, e) not in equipment_lanes
                for p, d, e in zip(holdout.pickup, holdout.delivery, holdout.equipment)
            ]
        ),
    )
    for equipment in ("Dry Van", "Flatbed", "Reefer"):
        add("equipment", equipment, holdout.equipment.eq(equipment))
    bands = pd.cut(distance, DISTANCE_EDGES, labels=DISTANCE_LABELS, right=False)
    for label in DISTANCE_LABELS:
        add("distance_miles", label, bands == label)
    add("weight_status", "missing", holdout.weight.isna())
    add("weight_status", "negative", holdout.weight.lt(0))
    add("weight_status", "positive", holdout.weight.gt(0))
    add("weight_status", "zero", holdout.weight.eq(0))
    binary("missing_row_market", holdout.market_index.isna())
    train_market = train.groupby("date").market_index.median()
    daily_market = holdout.groupby("date").market_index.median()
    q10, q90 = train_market.quantile([0.1, 0.9])
    day = holdout.date.map(daily_market)
    add("market_regime", "below_train_daily_p10", day.lt(q10))
    add("market_regime", "train_daily_p10_to_p90", day.between(q10, q90))
    add("market_regime", "above_train_daily_p90", day.gt(q90))
    add("market_regime", "all_daily_missing", day.isna())
    binary(
        "market_outside_train_range",
        day.lt(train_market.min()) | day.gt(train_market.max()),
    )
    daily_change = pd.concat([train_market, daily_market]).diff().abs()
    binary("abrupt_daily_market_move_ge_0p10", holdout.date.map(daily_change).ge(0.1))
    cities = city_coordinates(train).sort_values("city").reset_index(drop=True)
    point = cities[["lon", "lat"]].to_numpy()
    hull = ConvexHull(point)
    boundary = set(cities.iloc[hull.vertices].city)
    triangulation = Delaunay(point)
    outside = (
        triangulation.find_simplex(
            holdout[["pickup_lon", "pickup_lat"]].to_numpy(), tol=1e-9
        )
        < 0
    ) | (
        triangulation.find_simplex(
            holdout[["delivery_lon", "delivery_lat"]].to_numpy(), tol=1e-9
        )
        < 0
    )
    vertex = holdout.pickup.isin(boundary) | holdout.delivery.isin(boundary)
    add("geographic_boundary", "outside_training_hull", outside)
    add("geographic_boundary", "training_hull_vertex", ~outside & vertex)
    add("geographic_boundary", "interior", ~outside & ~vertex)
    direct_miles = haversine(
        holdout.pickup_lat,
        holdout.pickup_lon,
        holdout.delivery_lat,
        holdout.delivery_lon,
    )
    binary(
        "supplied_to_straight_line_ratio_gt2",
        distance / np.maximum(direct_miles, 1) > 2,
    )
    add("rpm_tail", "low_lt_0p5", rpm < 0.5)
    add("rpm_tail", "typical_0p5_to_5", (rpm >= 0.5) & (rpm <= 5))
    add("rpm_tail", "high_gt_5", rpm > 5)
    threshold = train.posted_rate.quantile(0.99)
    binary("rate_above_train_p99", actual > threshold)
    for month in ("2025-09", "2025-10"):
        add("month", month, holdout.date.dt.strftime("%Y-%m").eq(month))
    weeks = holdout.date - pd.to_timedelta(holdout.date.dt.weekday, unit="D")
    for week in sorted(weeks.unique()):
        add("week_start", str(pd.Timestamp(week).date()), weeks.eq(week))
    for day_name in (
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ):
        add("weekday", day_name, holdout.date.dt.day_name().eq(day_name))
    add("prediction_direction", "under", error < 0)
    add("prediction_direction", "over", error > 0)
    add("prediction_direction", "equal", error == 0)
    return pd.DataFrame(groups), {
        "daily_market_q10": float(q10),
        "daily_market_q90": float(q90),
        "daily_market_min": float(train_market.min()),
        "daily_market_max": float(train_market.max()),
        "posted_rate_p99": float(threshold),
        "hull_vertex_cities": sorted(boundary),
        "unseen_city_count": int(unseen.sum()),
        "unseen_directed_routes": int((~direct).sum()),
    }


def market_coverage():
    """Feature-only availability audit; never predict the final loads or chart."""
    context = pd.read_csv(
        ROOT / "validation.csv", usecols=["date", "market_index"], parse_dates=["date"]
    )
    daily = context.groupby("date").market_index.count()
    chart_dates = pd.read_csv(
        ROOT / "december-chart-inputs.csv", usecols=["date"], parse_dates=["date"]
    ).date
    lag_dates = {
        date - pd.Timedelta(days=offset)
        for date in chart_dates
        for offset in range(1, 8)
    }
    return {
        "final_feature_rows": len(context),
        "final_dates": len(daily),
        "dates_with_observed_market": int(daily.gt(0).sum()),
        "chart_dates": len(chart_dates),
        "chart_dates_with_observed_market": int(
            daily.reindex(chart_dates).fillna(0).gt(0).sum()
        ),
        "minimum_chart_daily_observations": int(daily.reindex(chart_dates).min()),
        "distinct_required_chart_lag_dates": len(lag_dates),
        "required_chart_lag_dates_covered": int(
            daily.reindex(sorted(lag_dates)).fillna(0).gt(0).sum()
        ),
        "assignment": "PDF permits feature engineering and requires every supplied validation load; no explicit market release timing or same-day aggregation permission is stated. README requires the fixed December inputs, which lack market values.",
        "retrospective_batch": "Conditional: observed same-day unlabeled batch medians and previously observed dates are available in the provided dataset.",
        "prospective": "Invalid as a fully informed deployment if same-day observations are not available when pricing. Strict chart-only inputs without supplied context cannot run the frozen market model.",
    }


def context_for(frame):
    return frame[["load_id", "date", "market_index"]]


def market_scenarios(candidate, holdout, reference):
    actual = holdout.posted_rate.to_numpy()
    features = holdout.drop(columns="posted_rate")
    distance = features.distance.to_numpy()
    dates = features.date
    rows = []

    def record(name, prediction, mask, subset, available):
        mask = np.asarray(mask, dtype=bool)
        result = metrics(actual[mask], prediction[mask], distance[mask])
        ref = metrics(actual[mask], reference[mask], distance[mask])
        change = prediction[mask] - reference[mask]
        rows.append(
            {
                "scenario": name,
                "subset": subset,
                "observed_market_rows": available,
                "reference_mae": ref["mae"],
                "mae_change": result["mae"] - ref["mae"],
                "mean_prediction_change": float(change.mean()),
                "mean_abs_prediction_change": float(np.abs(change).mean()),
                "max_abs_prediction_change": float(np.abs(change).max()),
                **result,
            }
        )

    def perturb(name, frame, affected=None, extra=None):
        context = context_for(frame)
        prediction = candidate.predict(frame, market_context=context)
        assert np.isfinite(prediction).all() and (prediction > 0).all()
        count = int(frame.market_index.notna().sum())
        record(name, prediction, np.ones(len(frame), dtype=bool), "all", count)
        if affected is not None:
            record(name, prediction, affected, "directly_affected_dates", count)
        if extra is not None:
            record(name, prediction, extra, "following_lag_dates", count)
        return prediction

    record(
        "full_observed_batch",
        reference,
        np.ones(len(features), dtype=bool),
        "all",
        int(features.market_index.notna().sum()),
    )
    monday = dates.dt.weekday.eq(0)
    perturb(
        "missing_mondays",
        features.assign(market_index=features.market_index.mask(monday)),
        monday,
    )
    for count in (1, 5):
        observed = (
            features.loc[features.market_index.notna()]
            .sort_values("load_id")
            .groupby("date")
            .head(count)
        )
        sparse = features.assign(
            market_index=features.market_index.where(
                features.index.isin(observed.index)
            )
        )
        perturb(f"sparse_{count}_observation_per_date", sparse)

    # Each batch is replayed as of that date. Earlier feature observations
    # arrive with a day delay; current-day index is genuinely unavailable.
    delayed = np.empty(len(features))
    for day in sorted(dates.unique()):
        present = dates.eq(day)
        current = features.loc[present].assign(market_index=np.nan)
        history = pd.concat(
            [context_for(features.loc[dates.lt(day)]), context_for(current)],
            ignore_index=True,
        )
        delayed[np.flatnonzero(present.to_numpy())] = candidate.predict(
            current, market_context=history
        )
    record(
        "one_day_release_delay", delayed, np.ones(len(features), dtype=bool), "all", 0
    )

    shock = dates.between("2025-09-15", "2025-09-21")
    lag_dates = dates.between("2025-09-22", "2025-09-28")
    for delta in (0.2, -0.2):
        shifted = features.assign(
            market_index=features.market_index + shock.astype(float) * delta
        )
        perturb(f"market_input_shock_{delta:+.2f}", shifted, shock, lag_dates)
    perturb("all_market_values_missing", features.assign(market_index=np.nan))
    try:
        candidate.predict(features.drop(columns="market_index"))
    except ValueError as exc:
        removal = {"status": "rejected", "reason": str(exc)}
    else:
        raise AssertionError(
            "Market-free inputs unexpectedly passed the frozen market model."
        )
    return pd.DataFrame(rows), removal


def batch_review(candidate, features, reference):
    """Assess invariance with explicit context and dependence without it."""
    context = context_for(features)
    rows = []

    def compare(name, prediction, expected, fixed):
        delta = np.abs(prediction - expected)
        if fixed:
            np.testing.assert_allclose(prediction, expected, rtol=1e-10, atol=1e-7)
        rows.append(
            {
                "case": name,
                "rows": len(expected),
                "fixed_observed_context": fixed,
                "mean_abs_prediction_difference": float(delta.mean()),
                "p95_abs_prediction_difference": float(np.quantile(delta, 0.95)),
                "max_abs_prediction_difference": float(delta.max()),
                "rows_changed_gt_1_cent": int((delta > 0.01).sum()),
            }
        )

    compare("implicit_full_batch", candidate.predict(features), reference, True)
    order = np.random.default_rng(SEED).permutation(len(features))
    reordered = features.iloc[order, ::-1]
    reversed_context = context.iloc[::-1, ::-1]
    compare(
        "row_and_column_reorder",
        candidate.predict(reordered, market_context=reversed_context),
        reference[order],
        True,
    )
    # Complete context preserves an identical date feature regardless of the
    # inference chunk. A singleton per date samples the whole holdout.
    daily_sample = np.flatnonzero(~features.date.duplicated().to_numpy())

    def chunked(batch, size, available):
        return np.concatenate(
            [
                candidate.predict(
                    batch.iloc[start : start + size], market_context=available
                )
                for start in range(0, len(batch), size)
            ]
        )

    for size, positions in (
        (1, daily_sample),
        (17, daily_sample),
        (1000, np.arange(len(features))),
    ):
        batch = features.iloc[positions]
        compare(
            f"fixed_context_chunks_{size}",
            chunked(batch, size, context),
            reference[positions],
            True,
        )
    for size, positions in (
        (1, daily_sample),
        (17, np.arange(len(features))),
        (1000, np.arange(len(features))),
    ):
        batch = features.iloc[positions]
        compare(
            f"implicit_context_chunks_{size}",
            chunked(batch, size, None),
            reference[positions],
            False,
        )
    prior_mask = features.date.lt(pd.Timestamp("2025-10-01")).to_numpy()
    changed = context.assign(
        market_index=context.market_index
        + 2 * context.date.ge(pd.Timestamp("2025-10-01"))
    )
    compare(
        "future_context_perturbation_earlier_dates",
        candidate.predict(features.loc[prior_mask], market_context=changed),
        reference[prior_mask],
        True,
    )
    optional = features.iloc[:100].drop(
        columns=["load_id", "quote_signal"], errors="ignore"
    )
    compare(
        "unused_optional_columns_removed",
        candidate.predict(optional, market_context=context),
        reference[:100],
        True,
    )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
        return
    assert_frozen()
    protocol = json.loads((OUT / "protocol.json").read_text())
    if (
        protocol["feature_code_sha256"] != file_sha(ROOT / "src/features.py")
        or protocol["model_code_sha256"] != file_sha(ROOT / "src/models.py")
        or protocol["evaluation_code_sha256"] != file_sha(Path(__file__))
    ):
        raise ValueError("Prediction implementation changed after preflight.")
    train = read_selection(ROOT / "train-test.csv")
    candidate = fit_frozen_candidate(train, FROZEN)
    baselines = {name: fit_model(train, REGISTRY[name]) for name in BASELINES}
    # The model and comparator fits are complete before this single guarded read.
    holdout = load_holdout_once(train)
    holdout.to_csv(CACHE / "private_holdout.csv", index=False)
    features = holdout.drop(columns="posted_rate")
    actual = holdout.posted_rate.to_numpy()
    distance = holdout.distance.to_numpy()
    context = context_for(features)
    names = [component.spec.name for component in candidate.components]
    component_raw = {
        component.spec.name: component.predict_raw(features, market_context=context)
        for component in candidate.components
    }
    predictions = {BLEND: candidate.predict(features, market_context=context)}
    predictions.update({name: np.maximum(component_raw[name], 1) for name in names})
    predictions.update(
        {
            name: model.predict(features, market_context=context)
            for name, model in baselines.items()
        }
    )
    np.testing.assert_allclose(
        predictions[BLEND],
        0.5 * (predictions[names[0]] + predictions[names[1]]),
        rtol=1e-10,
        atol=1e-7,
    )
    if not all(
        (np.isfinite(pred).all() and (pred > 0).all()) for pred in predictions.values()
    ):
        raise ValueError("Invalid holdout prediction.")
    pd.DataFrame({"load_id": holdout.load_id, "actual": actual, **predictions}).to_csv(
        CACHE / "private_reference_predictions.csv", index=False
    )
    primary = pd.DataFrame(
        [
            {"model": name, **metrics(actual, pred, distance)}
            for name, pred in predictions.items()
        ]
    )
    primary.to_csv(OUT / "holdout_metrics.csv", index=False)
    write_json(
        CACHE / "opened.json",
        {"status": "primary_metrics_saved", "frozen_sha256": EXPECTED_FROZEN_SHA},
    )
    print("Independent holdout evaluated exactly once.", flush=True)

    segments, cutpoints = forensic_groups(train, holdout, predictions[BLEND])
    segments.to_csv(OUT / "segments.csv", index=False)
    ci = paired_bootstrap(actual, distance, holdout.date, predictions)
    ci.to_csv(OUT / "bootstrap.csv", index=False)
    scenarios, removal = market_scenarios(candidate, holdout, predictions[BLEND])
    scenarios.to_csv(OUT / "market_scenarios.csv", index=False)
    batching = batch_review(candidate, features, predictions[BLEND])
    batching.to_csv(OUT / "batch_consistency.csv", index=False)
    # Reproduction compares predictions only, from the same frozen fit protocol.
    # No second label read and no second model-selection/evaluation pass.
    reproduced = fit_frozen_candidate(train, FROZEN).predict(
        features, market_context=context
    )
    np.testing.assert_allclose(reproduced, predictions[BLEND], rtol=1e-10, atol=1e-7)
    replay_delta = float(np.max(np.abs(reproduced - predictions[BLEND])))
    write_json(
        OUT / "verification.json",
        {
            "training_rows": len(train),
            "holdout_rows": len(holdout),
            "holdout_dates": holdout.date.nunique(),
            "holdout_label_reads": 1,
            "frozen_config_sha256": file_sha(FROZEN),
            "primary_predictions_sha256": hashlib.sha256(
                predictions[BLEND].tobytes()
            ).hexdigest(),
            "reproduced_prediction_values": len(reproduced),
            "maximum_reproduced_difference": replay_delta,
            "exact_numeric_equality": bool(
                np.array_equal(reproduced, predictions[BLEND])
            ),
            "component_floor_counts": {
                name: int((pred < 1).sum()) for name, pred in component_raw.items()
            },
            "cutpoints": cutpoints,
            "market_removal": removal,
            "market_availability": market_coverage(),
            "primary_metrics_reused": True,
            "no_final_predictions_generated": True,
        },
    )
    write_json(
        CACHE / "opened.json",
        {"status": "completed", "frozen_sha256": EXPECTED_FROZEN_SHA},
    )
    print(
        primary[["model", "rows", "mae", "rmse", "typical_mae", "mean_signed_error"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
