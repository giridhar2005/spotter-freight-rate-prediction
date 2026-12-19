"""Blind-deployment stress audit using January-August targets only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline

from src.audit_data import city_coordinates
from src.features import FreightFeatures
from src.models import fit_frozen_candidate
from src.phase2_experiments import SEED
from src.phase4_evaluate import FROZEN
from src.phase45_readiness import TRAIN_ROWS_THROUGH_AUGUST

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase475"
RANDOM_HELD_CITIES = [
    "Bakersfield",
    "Hartford",
    "Memphis",
    "New York",
    "San Antonio",
    "Toledo",
    "Tulsa",
    "Washington",
]
CHART_CITIES = ("Lexington", "Fort Wayne")
CLASSIFIER_FEATURES = [
    "distance_kmi",
    "flatbed",
    "reefer",
    "weight_10klb",
    "weight_missing",
    "weight_negative",
    "market_daily",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "weekday",
    "time_months",
]


def vector_haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Broadcast great-circle distances in miles for a reference point/array."""
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(
        *[
            np.radians(np.asarray(value, dtype=float))
            for value in (lat1, lon1, lat2, lon2)
        ]
    )
    a = np.sin((lat2 - lat1) / 2) ** 2
    a += np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.7613 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def read_development() -> pd.DataFrame:
    data = pd.read_csv(
        ROOT / "train-test.csv",
        nrows=TRAIN_ROWS_THROUGH_AUGUST,
        parse_dates=["date"],
    )
    if len(data) != 38_477 or data.date.max() >= pd.Timestamp("2025-09-01"):
        raise ValueError("Phase 4.75 is restricted to January-August development rows.")
    return data


def context_for(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["load_id", "date", "market_index"]].copy()


def score_metrics(actual: pd.Series, pred: np.ndarray, distance: pd.Series) -> dict:
    error = np.asarray(pred) - actual.to_numpy()
    typical = (actual.to_numpy() / distance.to_numpy() >= 0.5) & (
        actual.to_numpy() / distance.to_numpy() <= 5
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "signed_bias": float(np.mean(error)),
        "typical_mae": float(np.mean(np.abs(error[typical])))
        if typical.any()
        else np.nan,
    }


def append_scores(rows, experiment, cohort, actual, pred, distance):
    metrics = score_metrics(actual, pred, distance)
    for metric, value in metrics.items():
        rows.append(
            {
                "experiment": experiment,
                "cohort": cohort,
                "n": len(actual),
                "metric": metric,
                "value": value,
            }
        )
    return metrics


def block_ci(
    dates: pd.Series, paired_difference: np.ndarray, reps=2000
) -> tuple[float, float]:
    days = pd.date_range(
        pd.to_datetime(dates).min(), pd.to_datetime(dates).max(), freq="D"
    )
    normalized = pd.to_datetime(dates).dt.normalize()
    codes = pd.Categorical(normalized, categories=days, ordered=True).codes
    sums = np.bincount(codes, weights=paired_difference, minlength=len(days))
    counts = np.bincount(codes, minlength=len(days))
    rng = np.random.default_rng(SEED)
    length = 7
    nstarts = int(np.ceil(len(days) / length))
    samples = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, len(days), nstarts)
        ix = np.concatenate(
            [(start + np.arange(length)) % len(days) for start in starts]
        )[: len(days)]
        samples[i] = sums[ix].sum() / counts[ix].sum()
    return tuple(np.quantile(samples, [0.025, 0.975]))


def stratified_ap_intervals(
    y: np.ndarray, score: np.ndarray, distance_score: np.ndarray, reps: int = 1000
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Paired bootstrap AP differences, conditioning on rare-event counts."""
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(SEED)
    versus_prevalence, versus_distance = [], []
    prevalence = float(np.mean(y))
    for _ in range(reps):
        sample = np.concatenate(
            [
                rng.choice(positive, len(positive), replace=True),
                rng.choice(negative, len(negative), replace=True),
            ]
        )
        ap = average_precision_score(y[sample], score[sample])
        versus_prevalence.append(ap - prevalence)
        versus_distance.append(
            ap - average_precision_score(y[sample], distance_score[sample])
        )
    return (
        tuple(np.quantile(versus_prevalence, [0.025, 0.975])),
        tuple(np.quantile(versus_distance, [0.025, 0.975])),
    )


def historical_replay(data: pd.DataFrame, result_rows: list[dict]):
    windows = [
        ("through_apr_predict_may_jun", "2025-04-30", "2025-05-01", "2025-07-01"),
        ("through_jun_predict_jul_aug", "2025-06-30", "2025-07-01", "2025-09-01"),
    ]
    outputs = {}
    for name, cutoff, start, stop in windows:
        train = data[data.date <= cutoff]
        evaluation = data[data.date.ge(start) & data.date.lt(stop)].copy()
        model = fit_frozen_candidate(train, FROZEN)
        ctx = context_for(evaluation)
        pred = model.predict(evaluation, market_context=ctx)
        outputs[name] = {
            "train": train,
            "evaluation": evaluation,
            "model": model,
            "context": ctx,
            "prediction": pred,
        }
        append_scores(
            result_rows,
            "historical_replay",
            name,
            evaluation.posted_rate,
            pred,
            evaluation.distance,
        )
        horizon = (evaluation.date - pd.Timestamp(cutoff)).dt.days
        for label, mask in (
            ("days_1_30", horizon.between(1, 30)),
            ("days_31_62", horizon.between(31, 62)),
        ):
            if mask.any():
                append_scores(
                    result_rows,
                    "forecast_horizon",
                    f"{name}:{label}",
                    evaluation.loc[mask, "posted_rate"],
                    pred[mask.to_numpy()],
                    evaluation.loc[mask, "distance"],
                )
    return outputs


def shadow_comparison(outputs: dict, result_rows: list[dict]) -> dict:
    coords = city_coordinates(outputs["through_apr_predict_may_jun"]["train"])
    route = coords.set_index("city")
    lex = route.loc[CHART_CITIES[0], ["lat", "lon"]].to_numpy(dtype=float)
    fort = route.loc[CHART_CITIES[1], ["lat", "lon"]].to_numpy(dtype=float)
    route_results = []
    max_delta = 0.0
    total_rows = total_recovered = 0
    for name, payload in outputs.items():
        ev, model, ctx, full_pred = (
            payload[k] for k in ("evaluation", "model", "context", "prediction")
        )
        known = set(coords.city)
        recoverable = ev.pickup.isin(known) & ev.delivery.isin(known)
        shadow = ev.loc[recoverable].drop(
            columns=[
                "pickup_lat",
                "pickup_lon",
                "delivery_lat",
                "delivery_lon",
                "market_index",
            ]
        )
        shadow_pred = model.predict(shadow, market_context=ctx)
        reference = full_pred[recoverable.to_numpy()]
        actual = ev.loc[recoverable, "posted_rate"]
        delta = np.abs(shadow_pred - reference)
        max_delta = max(max_delta, float(delta.max(initial=0)))
        total_rows += len(ev)
        total_recovered += len(shadow)
        append_scores(
            result_rows,
            "december_shadow",
            f"{name}:full_info",
            actual,
            reference,
            ev.loc[recoverable, "distance"],
        )
        append_scores(
            result_rows,
            "december_shadow",
            f"{name}:chart_inputs_reconstructed",
            actual,
            shadow_pred,
            ev.loc[recoverable, "distance"],
        )
        result_rows.append(
            {
                "experiment": "december_shadow",
                "cohort": f"{name}:incremental_mae",
                "n": len(shadow),
                "metric": "incremental_mae",
                "value": float(
                    np.mean(np.abs(shadow_pred - actual.to_numpy()))
                    - np.mean(np.abs(reference - actual.to_numpy()))
                ),
            }
        )

        pickup_distance = vector_haversine(ev.pickup_lat, ev.pickup_lon, lex[0], lex[1])
        delivery_distance = vector_haversine(
            ev.delivery_lat, ev.delivery_lon, fort[0], fort[1]
        )
        route_like = (
            ev.equipment.eq("Dry Van")
            & ev.distance.between(250, 500)
            & ev.weight.abs().between(24_000, 40_000)
            & (pickup_distance <= 150)
            & (delivery_distance <= 150)
        )
        exact = ev.pickup.eq(CHART_CITIES[0]) & ev.delivery.eq(CHART_CITIES[1])
        for group, mask in (("route_like", route_like), ("exact_directed_lane", exact)):
            if mask.any():
                append_scores(
                    result_rows,
                    "chart_route_analogue",
                    f"{name}:{group}",
                    ev.loc[mask, "posted_rate"],
                    full_pred[mask.to_numpy()],
                    ev.loc[mask, "distance"],
                )
            route_results.append(
                {"window": name, "group": group, "rows": int(mask.sum())}
            )
    result_rows.append(
        {
            "experiment": "december_shadow",
            "cohort": "all_recoverable_rows",
            "n": total_recovered,
            "metric": "max_abs_prediction_difference",
            "value": max_delta,
        }
    )
    return {
        "shadow_rows": total_recovered,
        "all_window_rows": total_rows,
        "max_abs_prediction_difference": max_delta,
        "route_analogue_counts": route_results,
    }


def future_information_check(outputs: dict) -> dict:
    max_perturb = 0.0
    max_remove = 0.0
    max_reorder = 0.0
    max_chunk = 0.0
    for payload in outputs.values():
        ev, model, ctx, base = (
            payload[k] for k in ("evaluation", "model", "context", "prediction")
        )
        shuffled = ev.sample(frac=1, random_state=42)
        reord = model.predict(shuffled, market_context=ctx)
        inverse = pd.Series(reord, index=shuffled.index).reindex(ev.index).to_numpy()
        max_reorder = max(max_reorder, float(np.max(np.abs(base - inverse))))
        chunks = np.concatenate(
            [
                model.predict(ev.iloc[i : i + 137], market_context=ctx)
                for i in range(0, len(ev), 137)
            ]
        )
        max_chunk = max(max_chunk, float(np.max(np.abs(base - chunks))))
        dates = sorted(ev.date.dt.normalize().unique())
        for day in dates:
            day_rows = ev[ev.date.dt.normalize().eq(day)]
            future = pd.to_datetime(ctx.date).dt.normalize().gt(day)
            changed = ctx.copy()
            changed.loc[future, "market_index"] = (
                changed.loc[future, "market_index"].fillna(1) + 1000
            )
            pred_perturb = model.predict(day_rows, market_context=changed)
            max_perturb = max(
                max_perturb,
                float(
                    np.max(
                        np.abs(
                            pred_perturb - base[ev.index.get_indexer(day_rows.index)]
                        )
                    )
                ),
            )
            pred_removed = model.predict(day_rows, market_context=ctx.loc[~future])
            max_remove = max(
                max_remove,
                float(
                    np.max(
                        np.abs(
                            pred_removed - base[ev.index.get_indexer(day_rows.index)]
                        )
                    )
                ),
            )
    if max(max_perturb, max_remove, max_reorder, max_chunk) > 1e-8:
        raise AssertionError(
            "Prediction depended on future observations, order, or partition."
        )
    return {
        "future_perturb_max_delta": max_perturb,
        "future_removal_max_delta": max_remove,
        "row_order_max_delta": max_reorder,
        "137_row_chunk_max_delta": max_chunk,
    }


def joint_city_shift(
    data: pd.DataFrame, outputs: dict, result_rows: list[dict]
) -> dict:
    rows_out = []
    for name, payload in outputs.items():
        ev, train_all = payload["evaluation"], payload["train"]
        held = ev.pickup.isin(RANDOM_HELD_CITIES) | ev.delivery.isin(RANDOM_HELD_CITIES)
        train = train_all.loc[
            ~train_all.pickup.isin(RANDOM_HELD_CITIES)
            & ~train_all.delivery.isin(RANDOM_HELD_CITIES)
        ]
        if set(RANDOM_HELD_CITIES) & (set(train.pickup) | set(train.delivery)):
            raise AssertionError("Selected cities leaked into joint-stress training.")
        model = fit_frozen_candidate(train, FROZEN)
        context = context_for(ev)
        joint_pred = model.predict(ev, market_context=context)
        base_pred = payload["prediction"]
        y = ev.loc[held, "posted_rate"].to_numpy()
        distance = ev.loc[held, "distance"]
        dates = ev.loc[held, "date"]
        base = score_metrics(
            ev.loc[held, "posted_rate"], base_pred[held.to_numpy()], distance
        )
        joint = score_metrics(
            ev.loc[held, "posted_rate"], joint_pred[held.to_numpy()], distance
        )
        ci = block_ci(
            dates,
            np.abs(joint_pred[held.to_numpy()] - y)
            - np.abs(base_pred[held.to_numpy()] - y),
        )
        append_scores(
            result_rows,
            "joint_city_temporal",
            f"{name}:ordinary_held_city",
            ev.loc[held, "posted_rate"],
            base_pred[held.to_numpy()],
            distance,
        )
        append_scores(
            result_rows,
            "joint_city_temporal",
            f"{name}:city_excluded_held_city",
            ev.loc[held, "posted_rate"],
            joint_pred[held.to_numpy()],
            distance,
        )
        rows_out.append(
            {
                "window": name,
                "held_rows": int(held.sum()),
                "ordinary_mae": base["mae"],
                "joint_mae": joint["mae"],
                "mae_deterioration": joint["mae"] - base["mae"],
                "paired_7day_block_ci_low": ci[0],
                "paired_7day_block_ci_high": ci[1],
                "city_count": len(RANDOM_HELD_CITIES),
            }
        )
        result_rows.append(
            {
                "experiment": "joint_city_temporal",
                "cohort": f"{name}:mae_deterioration",
                "n": int(held.sum()),
                "metric": "mae_delta",
                "value": joint["mae"] - base["mae"],
                "ci_low": ci[0],
                "ci_high": ci[1],
            }
        )
    return {"held_cities": RANDOM_HELD_CITIES, "windows": rows_out}


def predictability(
    data: pd.DataFrame, result_rows: list[dict]
) -> tuple[pd.DataFrame, list[dict]]:
    scores = []
    if "rpm" not in data:
        data = data.copy()
        data["rpm"] = data.posted_rate / data.distance
    tail = data.rpm.gt(5) | data.rpm.lt(0.5)
    for month in range(5, 9):
        start, stop = (
            pd.Timestamp(2025, month, 1),
            pd.Timestamp(2025, month + 1, 1)
            if month < 12
            else pd.Timestamp(2026, 1, 1),
        )
        train, test = (
            data[data.date < start],
            data[data.date.ge(start) & data.date.lt(stop)],
        )
        pipe = FreightFeatures(True).fit(train)
        xt, xv = (
            pipe.transform(train),
            pipe.transform(test, market_context=context_for(test)),
        )
        y_train, y_test = (
            tail.loc[train.index].astype(int),
            tail.loc[test.index].astype(int),
        )
        model = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=7,
            min_samples_leaf=100,
            learning_rate=0.08,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        )
        model.fit(xt[CLASSIFIER_FEATURES], y_train)
        model_score = model.predict_proba(xv[CLASSIFIER_FEATURES])[:, 1]
        full_ap = average_precision_score(y_test, model_score)
        distance_model = make_pipeline(
            SimpleImputer(), LogisticRegression(max_iter=500, random_state=SEED)
        )
        distance_model.fit(np.log1p(train[["distance"]]), y_train)
        distance_score = distance_model.predict_proba(np.log1p(test[["distance"]]))[
            :, 1
        ]
        distance_ap = average_precision_score(y_test, distance_score)
        prevalence = float(y_test.mean())
        ci_prevalence, ci_distance = stratified_ap_intervals(
            y_test.to_numpy(), model_score, distance_score
        )
        scores.append(
            {
                "month": start.strftime("%Y-%m"),
                "n": len(test),
                "events": int(y_test.sum()),
                "prevalence": prevalence,
                "average_precision": float(full_ap),
                "distance_only_ap": float(distance_ap),
                "prevalence_baseline_ap": prevalence,
                "ap_delta_vs_prevalence_ci": list(ci_prevalence),
                "ap_delta_vs_distance_ci": list(ci_distance),
            }
        )
        for metric, value in (
            ("prevalence", prevalence),
            ("average_precision", full_ap),
            ("distance_only_ap", distance_ap),
        ):
            result_rows.append(
                {
                    "experiment": "exceptional_event_classifier",
                    "cohort": start.strftime("%Y-%m"),
                    "n": len(test),
                    "metric": metric,
                    "value": value,
                }
            )
        for metric, value, interval in (
            ("ap_delta_vs_prevalence", full_ap - prevalence, ci_prevalence),
            ("ap_delta_vs_distance", full_ap - distance_ap, ci_distance),
        ):
            result_rows.append(
                {
                    "experiment": "exceptional_event_classifier",
                    "cohort": start.strftime("%Y-%m"),
                    "n": len(test),
                    "metric": metric,
                    "value": value,
                    "ci_low": interval[0],
                    "ci_high": interval[1],
                }
            )
    return data.assign(exceptional_event=tail.astype(int)), scores


def matched_tail_comparables(data: pd.DataFrame) -> list[dict]:
    """Forensic nearest comparables; labels used here only for retrospective explanation."""
    data = data.copy()
    data["weight_abs"] = data.weight.abs()
    medians = data.weight_abs.groupby(data.equipment).transform("median")
    data["weight_abs"] = data.weight_abs.fillna(medians)
    data["market_daily"] = data.market_index.groupby(data.date).transform("median")
    rpm = data.posted_rate.to_numpy() / data.distance.to_numpy()
    ordinary = (rpm >= 0.5) & (rpm <= 5)
    summary = []
    for label, mask in (("high_gt_5_rpm", rpm > 5), ("low_lt_0p5_rpm", rpm < 0.5)):
        indexes = np.flatnonzero(mask)
        counts, dispersions, ratios = [], [], []
        for i in indexes:
            origin = vector_haversine(
                data.pickup_lat,
                data.pickup_lon,
                data.pickup_lat.iloc[i],
                data.pickup_lon.iloc[i],
            )
            dest = vector_haversine(
                data.delivery_lat,
                data.delivery_lon,
                data.delivery_lat.iloc[i],
                data.delivery_lon.iloc[i],
            )
            distance_tol = max(100, 0.20 * data.distance.iloc[i])
            weight_tol = np.maximum(10000, 0.25 * data.weight_abs.iloc[i])
            day_gap = (data.date - data.date.iloc[i]).abs().dt.days.to_numpy()
            peer = (
                ordinary
                & (data.equipment.to_numpy() == data.equipment.iloc[i])
                & (
                    np.abs(data.distance.to_numpy() - data.distance.iloc[i])
                    <= distance_tol
                )
                & (
                    np.abs(data.weight_abs.to_numpy() - data.weight_abs.iloc[i])
                    <= weight_tol
                )
                & (origin <= 200)
                & (dest <= 200)
                & (day_gap <= 30)
            )
            mi, ei = data.market_daily.iloc[i], data.market_daily.to_numpy()
            if np.isfinite(mi):
                peer &= np.isfinite(ei) & (np.abs(ei - mi) <= 0.10)
            else:
                peer &= ~np.isfinite(ei)
            peer[i] = False
            peer_rpm = rpm[peer]
            counts.append(len(peer_rpm))
            if len(peer_rpm) >= 3:
                med = np.median(peer_rpm)
                dispersions.append(1.4826 * np.median(np.abs(peer_rpm - med)))
                ratios.append(rpm[i] / med if med > 0 else np.nan)
        summary.append(
            {
                "event_type": label,
                "event_count": len(indexes),
                "events_with_3plus_comparables": int(np.sum(np.asarray(counts) >= 3)),
                "median_comparable_count": float(np.median(counts)),
                "median_comparable_RPM_scaled_MAD": float(np.median(dispersions))
                if dispersions
                else np.nan,
                "median_event_to_peer_RPM": float(np.nanmedian(ratios))
                if ratios
                else np.nan,
                "matching_rule": "same equipment; endpoint <=200mi each; distance <=max(100mi,20%); abs weight <=max(10k lb,25%); daily market <=0.10; date <=30d; ordinary peer RPM 0.5-5",
            }
        )
    return summary


def draw_figures(horizon_rows: pd.DataFrame, classifier_rows: list[dict]):
    palette = ["#173f5f", "#ed553b"]
    fig, ax = plt.subplots(figsize=(9, 5))
    view = horizon_rows[horizon_rows.metric.isin(["mae", "typical_mae"])].copy()
    view["label"] = view.cohort.map(
        {
            "through_apr_predict_may_jun": "Train through Apr\nMay–Jun",
            "through_apr_predict_may_jun:days_1_30": "Train through Apr\nDays 1–30",
            "through_apr_predict_may_jun:days_31_62": "Train through Apr\nDays 31–61",
            "through_jun_predict_jul_aug": "Train through Jun\nJul–Aug",
            "through_jun_predict_jul_aug:days_1_30": "Train through Jun\nDays 1–30",
            "through_jun_predict_jul_aug:days_31_62": "Train through Jun\nDays 31–62",
        }
    )
    view = view.pivot(index="label", columns="metric", values="value").reindex(
        [
            "Train through Apr\nMay–Jun",
            "Train through Apr\nDays 1–30",
            "Train through Apr\nDays 31–61",
            "Train through Jun\nJul–Aug",
            "Train through Jun\nDays 1–30",
            "Train through Jun\nDays 31–62",
        ]
    )
    x = np.arange(len(view))
    width = 0.38
    ax.bar(x - width / 2, view["mae"], width, color=palette[0], label="All-load MAE")
    ax.bar(
        x + width / 2,
        view["typical_mae"],
        width,
        color=palette[1],
        label="Typical-load MAE",
    )
    ax.set_xticks(x, view.index, fontsize=9)
    ax.set_ylabel("Absolute error (USD)")
    ax.set_title(
        "Frozen model error grows unevenly with forecast horizon",
        loc="left",
        fontweight="bold",
    )
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "historical_horizon_error.png", dpi=180, facecolor="white")
    plt.close(fig)

    c = pd.DataFrame(classifier_rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(c))
    w = 0.25
    ax.bar(x - w, c.average_precision, w, color="#173f5f", label="Chronological model")
    ax.bar(x, c.distance_only_ap, w, color="#ed553b", label="Distance only")
    ax.bar(x + w, c.prevalence, w, color="#b8c5d1", label="Event prevalence baseline")
    ax.set_xticks(x, c.month)
    ax.set_ylabel("Average precision")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1%}"))
    ax.set_title(
        "Exceptional-price warning signal varies by month",
        loc="left",
        fontweight="bold",
    )
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "exceptional_event_ap.png", dpi=180, facecolor="white")
    plt.close(fig)


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    data = read_development()
    result_rows = []
    outputs = historical_replay(data, result_rows)
    shadow = shadow_comparison(outputs, result_rows)
    future = future_information_check(outputs)
    joint = joint_city_shift(data, outputs, result_rows)
    labeled, classifier = predictability(data, result_rows)
    dispersion = matched_tail_comparables(labeled)
    for item in dispersion:
        result_rows.append(
            {
                "experiment": "matched_exceptional_price_dispersion",
                "cohort": item["event_type"],
                "n": item["event_count"],
                "metric": "events_with_3plus_comparables",
                "value": item["events_with_3plus_comparables"],
            }
        )
        result_rows.append(
            {
                "experiment": "matched_exceptional_price_dispersion",
                "cohort": item["event_type"],
                "n": item["event_count"],
                "metric": "median_comparable_RPM_scaled_MAD",
                "value": item["median_comparable_RPM_scaled_MAD"],
            }
        )
    pd.DataFrame(result_rows).to_csv(OUT / "experimental_results.csv", index=False)
    pd.DataFrame(dispersion).to_csv(OUT / "matched_tail_dispersion.csv", index=False)
    horizon = pd.DataFrame(
        [
            r
            for r in result_rows
            if r["experiment"] in ("historical_replay", "forecast_horizon")
        ]
    )
    draw_figures(horizon, classifier)
    summary = {
        "development_rows": len(data),
        "target_dates_end": str(data.date.max().date()),
        "seed": SEED,
        "frozen_configuration_sha256": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
        "method": {
            "historical_windows": [
                "fit through 2025-04-30; predict 2025-05-01 through 2025-06-30",
                "fit through 2025-06-30; predict 2025-07-01 through 2025-08-31",
            ],
            "exceptional_event": "posted_rate/distance > 5 or < 0.5 RPM",
            "classifier": "HistGradientBoostingClassifier, max_iter=100, max_leaf_nodes=7, min_samples_leaf=100, learning_rate=0.08, L2=1, early_stopping=False, seed=42",
            "classifier_features": CLASSIFIER_FEATURES,
            "average_precision_intervals": "1,000 paired class-stratified bootstrap replicates, seed 42",
            "distance_baseline": "log-distance logistic regression, chronological folds",
            "joint_city_bootstrap": "paired circular 7-day date blocks, 2,000 replicates, fixed eight-city stress set",
            "comparable_match": dispersion[0]["matching_rule"],
            "same_day_market": "full unlabeled evaluation-window date median, fixed immutable context",
        },
        "rolling_windows": {
            name: {
                "train_rows": len(v["train"]),
                "evaluation_rows": len(v["evaluation"]),
            }
            for name, v in outputs.items()
        },
        "shadow": shadow,
        "future_information": future,
        "joint_city_temporal": joint,
        "exceptional_classifier": classifier,
        "matched_dispersion": dispersion,
        "holdout_accessed": False,
        "final_predictions_generated": False,
        "warning": "All historical windows were previously used during development; findings are not independent holdout evidence.",
    }
    (OUT / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    run()
