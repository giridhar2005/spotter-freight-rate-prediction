"""Decision-oriented freight EDA. All price analyses end on 2025-08-31."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import wasserstein_distance

from src.audit_data import city_coordinates, haversine
from src.phase2_experiments import (
    FEATURES,
    HUBER_PARAMS,
    MODEL_NAMES,
    SELECTION_END,
    TREE_PARAMS,
    city_stress,
    robust_distance_fit,
    temporal_experiments,
)

ROOT = Path(__file__).resolve().parents[1]
DISTANCE_EDGES = [0, 150, 300, 600, 1000, 1500, 2200, np.inf]
DISTANCE_LABELS = [
    "<150",
    "150–299",
    "300–599",
    "600–999",
    "1000–1499",
    "1500–2199",
    "2200+",
]
WEIGHT_EDGES = [0, 18000, 26000, 34000, 42000, np.inf]
WEIGHT_LABELS = ["<18k", "18–26k", "26–34k", "34–42k", "42k+"]


def load_analysis_data(directory: Path):
    """Read labels only from the chronological prefix ending in August.

    The feature-only read establishes the boundary before the labeled read.
    An unordered input fails closed rather than exposing the holdout labels.
    """
    train_path = directory / "train-test.csv"
    features = pd.read_csv(
        train_path, usecols=lambda name: name != "posted_rate", parse_dates=["date"]
    )
    if not features.date.is_monotonic_increasing or features.date.isna().any():
        raise ValueError(
            "Chronological complete dates are required to isolate the holdout."
        )
    count = int(features.date.lt(SELECTION_END).sum())
    selection = pd.read_csv(train_path, nrows=count, parse_dates=["date"])
    if selection.date.max() >= SELECTION_END or not selection.load_id.equals(
        features.load_id.iloc[:count]
    ):
        raise ValueError("Selection prefix does not match the feature-only dates/IDs.")
    selection["rpm"] = selection.posted_rate / selection.distance
    holdout = features.iloc[count:].copy()
    final = pd.read_csv(directory / "validation.csv", parse_dates=["date"])
    if "posted_rate" in final or "posted_rate" in holdout:
        raise ValueError("Feature-only comparison frames must not contain targets.")
    return selection, holdout, final


def distance_band(values):
    return pd.cut(values, DISTANCE_EDGES, labels=DISTANCE_LABELS, right=False)


def price_distance(selection: pd.DataFrame) -> pd.DataFrame:
    grouped = selection.assign(distance_band=distance_band(selection.distance)).groupby(
        ["equipment", "distance_band"], observed=True
    )
    return grouped.agg(
        rows=("rpm", "size"),
        distance_median=("distance", "median"),
        rate_median=("posted_rate", "median"),
        rate_q25=("posted_rate", lambda s: s.quantile(0.25)),
        rate_q75=("posted_rate", lambda s: s.quantile(0.75)),
        rpm_median=("rpm", "median"),
        rpm_q25=("rpm", lambda s: s.quantile(0.25)),
        rpm_q75=("rpm", lambda s: s.quantile(0.75)),
    ).reset_index()


def monthly_structure(selection: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    coefficients, associations = [], []
    for name, month in selection.groupby(selection.date.dt.strftime("%Y-%m")):
        residual = pd.Series(index=month.index, dtype=float)
        for equipment, group in month.groupby("equipment"):
            intercept, slope = robust_distance_fit(group)
            residual.loc[group.index] = (
                group.posted_rate - intercept - slope * group.distance
            ) / group.distance
            coefficients.append(
                {
                    "month": name,
                    "equipment": equipment,
                    "rows": len(group),
                    "intercept_usd": intercept,
                    "slope_usd_per_mile": slope,
                    "distance_median": group.distance.median(),
                    "rpm_median": group.rpm.median(),
                }
            )
        daily_frame = month.assign(residual_rpm=residual)
        daily = daily_frame.groupby("date").agg(
            market=("market_index", "median"), residual_rpm=("residual_rpm", "median")
        )
        market_deviation = month.market_index - month.groupby(
            "date"
        ).market_index.transform("median")
        residual_deviation = residual - daily_frame.groupby(
            "date"
        ).residual_rpm.transform("median")
        positive = month.weight.gt(0)
        regular = month.rpm.le(5)
        associations.append(
            {
                "month": name,
                "rows": len(month),
                "rate_median": month.posted_rate.median(),
                "rpm_median": month.rpm.median(),
                "distance_median": month.distance.median(),
                "market_median": month.market_index.median(),
                "distance_price_spearman": month.distance.corr(
                    month.posted_rate, method="spearman"
                ),
                "distance_rpm_spearman": month.distance.corr(
                    month.rpm, method="spearman"
                ),
                "quote_rpm_pearson": month.quote_signal.corr(month.rpm),
                "quote_rpm_pearson_le5": month.loc[regular, "quote_signal"].corr(
                    month.loc[regular, "rpm"]
                ),
                "weight_residual_rpm_spearman": month.loc[positive, "weight"].corr(
                    residual[positive], method="spearman"
                ),
                "daily_market_residual_rpm_pearson": daily.market.corr(
                    daily.residual_rpm
                ),
                # Change in daily median residual RPM associated with +0.1
                # market-index units, estimated within the same month.
                "daily_market_residual_rpm_per_0p1": 0.1
                * daily.market.cov(daily.residual_rpm)
                / daily.market.var(),
                "within_day_market_residual_rpm_spearman": market_deviation.corr(
                    residual_deviation, method="spearman"
                ),
            }
        )
    for equipment, group in selection.groupby("equipment"):
        intercept, slope = robust_distance_fit(group)
        coefficients.append(
            {
                "month": "Jan–Aug",
                "equipment": equipment,
                "rows": len(group),
                "intercept_usd": intercept,
                "slope_usd_per_mile": slope,
                "distance_median": group.distance.median(),
                "rpm_median": group.rpm.median(),
            }
        )
    return pd.DataFrame(coefficients), pd.DataFrame(associations)


def tail_label(rpm):
    return np.select(
        [rpm.gt(5), rpm.lt(0.5)], ["high_gt5", "low_lt0p5"], default="central"
    )


def outlier_summary(
    selection: pd.DataFrame, oof: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    data = selection.assign(
        tail=tail_label(selection.rpm),
        distance_band=distance_band(selection.distance),
        high=selection.rpm.gt(5),
        low=selection.rpm.lt(0.5),
    )
    by_distance = (
        data.groupby("distance_band", observed=True)
        .agg(rows=("rpm", "size"), high_rows=("high", "sum"), low_rows=("low", "sum"))
        .reset_index()
    )
    by_equipment = (
        data.groupby("equipment")
        .agg(rows=("rpm", "size"), high_rows=("high", "sum"), low_rows=("low", "sum"))
        .reset_index()
    )
    by_both = (
        data.groupby(["equipment", "distance_band"], observed=True)
        .agg(rows=("rpm", "size"), high_rows=("high", "sum"), low_rows=("low", "sum"))
        .reset_index()
    )
    for table in (by_distance, by_equipment, by_both):
        table["high_pct"] = 100 * table.high_rows / table.rows
        table["low_pct"] = 100 * table.low_rows / table.rows

    keys = ["pickup", "delivery", "equipment"]
    central = data[data["tail"].eq("central")]
    peers = central.groupby(keys).rpm.agg(peer_rows="size", peer_median_rpm="median")
    joined = data.join(peers, on=keys)
    # Only examine the matched peer ratio where at least three central loads
    # provide a reasonably informative (still unadjusted) lane/equipment reference.
    joined["peer_other_rows"] = joined.peer_rows.fillna(0) - joined["tail"].eq(
        "central"
    ).astype(int)
    joined["rpm_peer_ratio"] = (joined.rpm / joined.peer_median_rpm).where(
        joined.peer_other_rows.ge(3) & joined["tail"].ne("central")
    )
    summary = []
    for label, group in joined.groupby("tail"):
        ratios = group.rpm_peer_ratio.dropna()
        summary.append(
            {
                "tail": label,
                "rows": len(group),
                "distance_median": group.distance.median(),
                "short_lt300_pct": 100 * group.distance.lt(300).mean(),
                "rate_median": group.posted_rate.median(),
                "rpm_median": group.rpm.median(),
                "weight_missing_pct": 100 * group.weight.isna().mean(),
                "weight_negative_pct": 100 * group.weight.lt(0).mean(),
                "market_missing_pct": 100 * group.market_index.isna().mean(),
                "distinct_directed_lanes": len(
                    group[["pickup", "delivery"]].drop_duplicates()
                ),
                "matched_peer_rows": int(group.peer_other_rows.ge(3).sum()),
                "rpm_peer_ratio_q25": ratios.quantile(0.25) if len(ratios) else np.nan,
                "rpm_peer_ratio_median": ratios.median() if len(ratios) else np.nan,
                "rpm_peer_ratio_q75": ratios.quantile(0.75) if len(ratios) else np.nan,
            }
        )
    distribution = []
    for name, group in (
        ("all", data),
        ("exclude_high_only", data[~data.high]),
        ("central_only", central),
    ):
        distribution.append(
            {
                "subset": name,
                "rows": len(group),
                "rate_mean": group.posted_rate.mean(),
                "rate_median": group.posted_rate.median(),
                "rate_sd": group.posted_rate.std(),
                "rpm_mean": group.rpm.mean(),
                "rpm_median": group.rpm.median(),
                "rpm_sd": group.rpm.std(),
                "rpm_q01": group.rpm.quantile(0.01),
                "rpm_q99": group.rpm.quantile(0.99),
            }
        )
    error = oof.geo_market_huber - oof.posted_rate
    totals = (
        pd.DataFrame(
            {
                "tail": tail_label(oof.rpm),
                "abs_error": error.abs(),
                "sq_error": error**2,
            }
        )
        .groupby("tail")
        .agg(
            rows=("abs_error", "size"),
            mae=("abs_error", "mean"),
            absolute_error_sum=("abs_error", "sum"),
            squared_error_sum=("sq_error", "sum"),
        )
    )
    totals["row_pct"] = 100 * totals.rows / totals.rows.sum()
    totals["absolute_error_pct"] = (
        100 * totals.absolute_error_sum / totals.absolute_error_sum.sum()
    )
    totals["squared_error_pct"] = (
        100 * totals.squared_error_sum / totals.squared_error_sum.sum()
    )
    return {
        "tail_by_distance": by_distance,
        "tail_by_equipment": by_equipment,
        "tail_by_both": by_both,
        "tail_summary": pd.DataFrame(summary),
        "filter_sensitivity": pd.DataFrame(distribution),
        "tail_oof_errors": totals.reset_index(),
    }


def weight_calendar_market(oof):
    # OOF residuals from nested models preserve the evaluated month's independence.
    data = oof.assign(
        weight_status=np.select(
            [oof.weight.isna(), oof.weight.lt(0)],
            ["missing", "negative"],
            default="positive",
        ),
        weight_band=pd.cut(
            oof.weight.abs(), WEIGHT_EDGES, labels=WEIGHT_LABELS, right=False
        ),
        cost_residual_rpm=(oof.posted_rate - oof.fixed_distance_huber) / oof.distance,
        weight_residual_rpm=(oof.posted_rate - oof.weight_huber) / oof.distance,
        calendar_residual_rpm=(oof.posted_rate - oof.calendar_huber) / oof.distance,
        market_residual_rpm=(oof.posted_rate - oof.day_market_huber) / oof.distance,
        day_market=oof.groupby("date").market_index.transform("median"),
    )
    data["weight_band"] = data.weight_band.cat.add_categories("missing").fillna(
        "missing"
    )
    weight = (
        data.groupby(["weight_status", "weight_band"], observed=True)
        .agg(
            rows=("rpm", "size"),
            residual_rpm_median=("cost_residual_rpm", "median"),
            rate_median=("posted_rate", "median"),
            distance_median=("distance", "median"),
        )
        .reset_index()
    )
    days = data.groupby("date").agg(
        market_median=("day_market", "median"),
        before_calendar=("weight_residual_rpm", "median"),
        before_market=("calendar_residual_rpm", "median"),
        after_market=("market_residual_rpm", "median"),
    )
    weekday = (
        days.groupby(days.index.day_name())
        .agg(
            dates=("market_median", "size"),
            market_median=("market_median", "median"),
            before_calendar=("before_calendar", "median"),
            before_market=("before_market", "median"),
            after_market=("after_market", "median"),
        )
        .reindex(
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
        )
        .reset_index(names="weekday")
    )
    interactions = (
        data.assign(
            distance_band=distance_band(data.distance),
            market_band=pd.cut(
                data.day_market,
                [-np.inf, 1, 1.15, np.inf],
                labels=["<1.00", "1.00–1.15", "≥1.15"],
                right=False,
            ),
        )
        .groupby(["equipment", "distance_band", "market_band"], observed=True)
        .agg(
            rows=("rpm", "size"),
            median_residual_rpm=("calendar_residual_rpm", "median"),
            median_rpm=("rpm", "median"),
        )
        .reset_index()
    )
    return weight, weekday, interactions


def nearest_city_table(
    known: pd.DataFrame, incoming: pd.DataFrame, frame: pd.DataFrame
) -> pd.DataFrame:
    unseen = incoming.loc[~incoming.city.isin(known.city)].copy()
    hull = Delaunay(known[["lon", "lat"]].to_numpy())
    nearest = []
    for row in unseen.itertuples():
        distances = np.array(
            [haversine(row.lat, row.lon, p.lat, p.lon) for p in known.itertuples()]
        )
        neighbor = known.iloc[int(distances.argmin())]
        contains = hull.find_simplex([[row.lon, row.lat]])[0] >= 0
        affected = frame.pickup.eq(row.city) | frame.delivery.eq(row.city)
        nearest.append(
            {
                "city": row.city,
                "lat": row.lat,
                "lon": row.lon,
                "nearest_city": neighbor.city,
                "nearest_lat": neighbor.lat,
                "nearest_lon": neighbor.lon,
                "nearest_miles": distances.min(),
                "inside_coordinate_hull": bool(contains),
                "affected_rows": int(affected.sum()),
                "pickup_rows": int(frame.pickup.eq(row.city).sum()),
                "delivery_rows": int(frame.delivery.eq(row.city).sum()),
                "affected_distance_median": frame.loc[affected, "distance"].median(),
            }
        )
    return pd.DataFrame(nearest)


def geographic_coverage(selection, holdout, final):
    known = city_coordinates(selection).sort_values("city").reset_index(drop=True)
    incoming = city_coordinates(final).sort_values("city").reset_index(drop=True)
    nearest = nearest_city_table(known, incoming, final)
    coverage, distance_rows = [], []
    lanes = ["pickup", "delivery"]
    lane_eq = lanes + ["equipment"]
    lane_set = pd.MultiIndex.from_frame(selection[lanes].drop_duplicates())
    lane_equipment_set = pd.MultiIndex.from_frame(selection[lane_eq].drop_duplicates())
    for period, frame in (
        ("Jan–Aug", selection),
        ("Sep–Oct features", holdout),
        ("Nov–Dec features", final),
    ):
        unseen_rows = ~frame.pickup.isin(known.city) | ~frame.delivery.isin(known.city)
        unseen_lanes = ~pd.MultiIndex.from_frame(frame[lanes]).isin(lane_set)
        unseen_lanes_eq = ~pd.MultiIndex.from_frame(frame[lane_eq]).isin(
            lane_equipment_set
        )
        coverage.append(
            {
                "period": period,
                "rows": len(frame),
                "unique_directed_lanes": len(frame[lanes].drop_duplicates()),
                "rows_unseen_city": int(unseen_rows.sum()),
                "rows_unseen_lane": int(unseen_lanes.sum()),
                "rows_unseen_lane_known_cities": int(
                    (unseen_lanes & ~unseen_rows).sum()
                ),
                "rows_unseen_lane_equipment": int(unseen_lanes_eq.sum()),
            }
        )
        for label, mask in (
            ("known_cities", ~unseen_rows),
            ("unseen_city", unseen_rows),
        ):
            distances = frame.loc[mask, "distance"]
            if not distances.empty:
                distance_rows.append(
                    {
                        "period": period,
                        "subset": label,
                        "rows": len(distances),
                        "distance_q25": distances.quantile(0.25),
                        "distance_median": distances.median(),
                        "distance_q75": distances.quantile(0.75),
                    }
                )
    counts = selection.groupby(lane_eq).size()
    info = {
        "known_cities": len(known),
        "unseen_cities": len(nearest),
        "train_lane_equipment_combinations": len(counts),
        "train_lane_equipment_median_rows": counts.median(),
        "train_lane_equipment_combos_lt5": int(counts.lt(5).sum()),
        "train_rows_in_lane_equipment_combos_lt5": int(counts[counts.lt(5)].sum()),
    }
    return nearest, pd.DataFrame(coverage), pd.DataFrame(distance_rows), info, known


def directional_pricing(oof):
    """Compare opposite directions after the no-geo market formula removes major load effects."""
    data = oof.assign(
        residual_rpm=(oof.posted_rate - oof.day_market_huber) / oof.distance
    )
    data["half"] = np.where(data.date.dt.month.le(6), "May–Jun", "Jul–Aug")
    city = []
    for side in ("pickup", "delivery"):
        for (name, half), group in data.groupby([side, "half"]):
            city.append(
                {
                    "side": side,
                    "city": name,
                    "half": half,
                    "rows": len(group),
                    "median_residual_rpm": group.residual_rpm.median(),
                }
            )
    cities = pd.DataFrame(city)
    repeat = {}
    for side, frame in cities.groupby("side"):
        pivot = frame.pivot(index="city", columns="half", values="median_residual_rpm")
        repeat[side] = pivot["May–Jun"].corr(pivot["Jul–Aug"], method="spearman")

    data["city_a"] = np.where(data.pickup.lt(data.delivery), data.pickup, data.delivery)
    data["city_b"] = np.where(data.pickup.lt(data.delivery), data.delivery, data.pickup)
    data["direction"] = np.where(data.pickup.eq(data.city_a), "ab", "ba")
    rows = []
    for (city_a, city_b), pair in data.groupby(["city_a", "city_b"]):
        ab, ba = pair[pair.direction.eq("ab")], pair[pair.direction.eq("ba")]
        # Minimum support is descriptive, not a train-time filtering rule.
        if min(len(ab), len(ba)) < 4:
            continue
        delta = ab.residual_rpm.median() - ba.residual_rpm.median()
        halves = []
        for half in ("May–Jun", "Jul–Aug"):
            ab_half, ba_half = ab[ab.half.eq(half)], ba[ba.half.eq(half)]
            halves.append(
                ab_half.residual_rpm.median() - ba_half.residual_rpm.median()
                if min(len(ab_half), len(ba_half)) >= 2
                else np.nan
            )
        rows.append(
            {
                "city_a": city_a,
                "city_b": city_b,
                "ab_rows": len(ab),
                "ba_rows": len(ba),
                "ab_median_distance": ab.distance.median(),
                "ba_median_distance": ba.distance.median(),
                "ab_median_raw_rpm": ab.rpm.median(),
                "ba_median_raw_rpm": ba.rpm.median(),
                "ab_median_residual_rpm": ab.residual_rpm.median(),
                "ba_median_residual_rpm": ba.residual_rpm.median(),
                "ab_minus_ba_rpm": delta,
                "may_jun_delta": halves[0],
                "jul_aug_delta": halves[1],
            }
        )
    pairs = pd.DataFrame(rows)
    repeated = pairs.dropna(subset=["may_jun_delta", "jul_aug_delta"])
    info = {
        "city_residual_rank_repeat_spearman": repeat,
        "origin_destination_rank_spearman": {
            half: cities.loc[cities.half.eq(half)]
            .pivot(index="city", columns="side", values="median_residual_rpm")
            .corr(method="spearman")
            .loc["pickup", "delivery"]
            for half in ("May–Jun", "Jul–Aug")
        },
        "supported_reverse_pairs": len(pairs),
        "median_absolute_directional_gap_rpm": pairs.ab_minus_ba_rpm.abs().median(),
        "median_absolute_raw_directional_gap_rpm": (
            pairs.ab_median_raw_rpm - pairs.ba_median_raw_rpm
        )
        .abs()
        .median(),
        "median_absolute_directional_distance_gap_miles": (
            pairs.ab_median_distance - pairs.ba_median_distance
        )
        .abs()
        .median(),
        "pairs_supported_in_both_halves": len(repeated),
        "sign_agreement": float(
            (np.sign(repeated.may_jun_delta) == np.sign(repeated.jul_aug_delta)).mean()
        ),
        "half_delta_spearman": repeated.may_jun_delta.corr(
            repeated.jul_aug_delta, method="spearman"
        ),
    }
    # Assess whether geographic premium rankings survive low and high market
    # days. Center city medians within each regime to remove common level bias.
    daily_market = data.groupby("date").market_index.transform("median")
    data["market_regime"] = np.select(
        [daily_market.lt(1), daily_market.ge(1.15)], ["low", "high"], default="middle"
    )
    market_rows = []
    market_repeat = {}
    for side in ("pickup", "delivery"):
        grouped = (
            data[data.market_regime.ne("middle")]
            .groupby([side, "market_regime"])
            .residual_rpm.agg(rows="size", residual_rpm="median")
            .reset_index(names=["city", "regime"])
        )
        wide = grouped.pivot(
            index="city", columns="regime", values=["rows", "residual_rpm"]
        ).dropna()
        wide = wide.loc[wide["rows"].min(axis=1).ge(20)]
        premiums = wide["residual_rpm"] - wide["residual_rpm"].median()
        market_repeat[side] = {
            "supported_cities": len(wide),
            "rank_spearman": premiums.low.corr(premiums.high, method="spearman"),
            "median_abs_centered_premium_gap_rpm": (premiums.low - premiums.high)
            .abs()
            .median(),
        }
        for city, row in wide.iterrows():
            market_rows.append(
                {
                    "side": side,
                    "city": city,
                    "low_rows": int(row[("rows", "low")]),
                    "high_rows": int(row[("rows", "high")]),
                    "low_centered_residual_rpm": premiums.loc[city, "low"],
                    "high_centered_residual_rpm": premiums.loc[city, "high"],
                }
            )
    info["city_market_regime_repeat"] = market_repeat
    return cities, pairs, pd.DataFrame(market_rows), info


def diagnostic_segments(oof):
    """Reveal systematic bias and error changes in physically meaningful segments."""
    distance_rows, weight_rows, tail_rows = [], [], []
    data = oof.assign(
        distance_band=distance_band(oof.distance),
        weight_status=np.select(
            [oof.weight.isna(), oof.weight.lt(0)],
            ["missing", "negative"],
            default="positive",
        ),
    )
    for name in (
        "fixed_distance_huber",
        "geo_date_huber",
        "geo_market_huber",
        "curve_geo_date_huber",
        "curve_geo_market_huber",
        "curve_market_trend_huber",
        "geo_market_tree",
    ):
        for band, group in data.groupby("distance_band", observed=True):
            error = group[name] - group.posted_rate
            central = group.rpm.between(0.5, 5)
            distance_rows.append(
                {
                    "model": name,
                    "distance_band": band,
                    "rows": len(group),
                    "mae": error.abs().mean(),
                    "median_signed_error": error.median(),
                    "central_median_signed_error": error[central].median(),
                    "central_mae": error[central].abs().mean(),
                }
            )
    for name in ("fixed_distance_huber", "weight_huber"):
        for status, group in data.groupby("weight_status"):
            error = group[name] - group.posted_rate
            weight_rows.append(
                {
                    "model": name,
                    "weight_status": status,
                    "rows": len(group),
                    "mae": error.abs().mean(),
                    "median_signed_error": error.median(),
                }
            )
    for name in MODEL_NAMES:
        for tail, group in data.groupby(tail_label(data.rpm)):
            error = group[name] - group.posted_rate
            tail_rows.append(
                {
                    "model": name,
                    "tail": tail,
                    "rows": len(group),
                    "mae": error.abs().mean(),
                    "median_signed_error": error.median(),
                }
            )
    return (
        pd.DataFrame(distance_rows),
        pd.DataFrame(weight_rows),
        pd.DataFrame(tail_rows),
    )


def december_support(
    directory: Path, selection: pd.DataFrame, final: pd.DataFrame
) -> dict:
    """Check availability and range for the fixed chart, with no predictions."""
    chart = pd.read_csv(
        directory / "december-chart-inputs.csv",
        parse_dates=["date"],
        usecols=lambda name: name != "predicted_rate",
    )
    fixed = chart.iloc[0]
    route = selection.pickup.eq(fixed.pickup) & selection.delivery.eq(fixed.delivery)
    equipment = selection.equipment.eq(fixed.equipment)
    before = selection.groupby("date").market_index.median()
    daily = final.groupby("date").market_index.agg(["count", "median"])
    december = daily.reindex(chart.date)
    q10, q90 = before.quantile([0.1, 0.9])
    cities = city_coordinates(selection).set_index("city")
    return {
        "dates": len(chart),
        "observed_market_dates": int(december["count"].gt(0).sum()),
        "min_observed_market_count_per_date": int(december["count"].min()),
        "selection_daily_market_min": before.min(),
        "selection_daily_market_max": before.max(),
        "selection_daily_market_q10": q10,
        "selection_daily_market_q90": q90,
        "december_daily_market_min": december["median"].min(),
        "december_daily_market_max": december["median"].max(),
        "december_days_outside_selection_minmax": int(
            (~december["median"].between(before.min(), before.max())).sum()
        ),
        "december_days_below_selection_q10": int(december["median"].lt(q10).sum()),
        "route_rows": int(route.sum()),
        "route_equipment_rows": int((route & equipment).sum()),
        "route_equipment_abs_weight_min": selection.loc[route & equipment, "weight"]
        .abs()
        .min(),
        "route_equipment_abs_weight_max": selection.loc[route & equipment, "weight"]
        .abs()
        .max(),
        "route_distance_median": selection.loc[route, "distance"].median(),
        "route_distance_min": selection.loc[route, "distance"].min(),
        "route_distance_max": selection.loc[route, "distance"].max(),
        "chart_distance": float(fixed.distance),
        "chart_weight": float(fixed.weight),
        "cities_covered": bool(
            fixed.pickup in cities.index and fixed.delivery in cities.index
        ),
    }


def population_stability(reference, comparison) -> float:
    """PSI using the reference's decile edges, with 0.5 count smoothing."""
    ref, cmp = np.asarray(reference), np.asarray(comparison)
    interior = np.unique(np.quantile(ref, np.arange(1, 10) / 10))
    # Drop endpoint cuts; otherwise constant or heavily tied features create
    # zero-width/empty edge bins with arbitrary interpretation.
    interior = interior[(interior > ref.min()) & (interior < ref.max())]
    if not len(interior):
        return np.nan
    edges = np.r_[-np.inf, interior, np.inf]
    p = np.histogram(ref, bins=edges)[0] + 0.5
    q = np.histogram(cmp, bins=edges)[0] + 0.5
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def shift_tables(selection, holdout, final):
    reference = selection.drop(columns=["posted_rate", "rpm"])
    numeric_rows, categories, months = [], [], []
    columns = [
        "distance",
        "weight_abs",
        "market_index",
        "quote_signal",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]
    for name, left, right in (
        ("Jan–Aug vs Sep–Oct", reference, holdout),
        ("Jan–Aug vs Nov–Dec", reference, final),
        ("Jan–Oct vs Nov–Dec", pd.concat([reference, holdout]), final),
    ):
        left = left.assign(weight_abs=left.weight.abs())
        right = right.assign(weight_abs=right.weight.abs())
        for column in columns:
            a, b = left[column].dropna(), right[column].dropna()
            iqr = a.quantile(0.75) - a.quantile(0.25)
            wd = wasserstein_distance(a, b)
            numeric_rows.append(
                {
                    "comparison": name,
                    "feature": column,
                    "reference_rows": len(a),
                    "comparison_rows": len(b),
                    "ref_q10": a.quantile(0.1),
                    "ref_median": a.median(),
                    "ref_q90": a.quantile(0.9),
                    "cmp_q10": b.quantile(0.1),
                    "cmp_median": b.median(),
                    "cmp_q90": b.quantile(0.9),
                    "ref_missing_pct": 100 * left[column].isna().mean(),
                    "cmp_missing_pct": 100 * right[column].isna().mean(),
                    "wasserstein": wd,
                    "wasserstein_ref_iqr": wd / iqr if iqr else np.nan,
                    "psi": population_stability(a, b),
                }
            )
        a, b = (
            left.assign(weekday=left.date.dt.day_name()),
            right.assign(weekday=right.date.dt.day_name()),
        )
        for column in ("equipment", "weekday"):
            for value in sorted(set(a[column]) | set(b[column])):
                p, q = a[column].eq(value).mean(), b[column].eq(value).mean()
                categories.append(
                    {
                        "comparison": name,
                        "feature": column,
                        "category": value,
                        "ref_pct": 100 * p,
                        "cmp_pct": 100 * q,
                        "change_pp": 100 * (q - p),
                    }
                )
        for feature, mask_left, mask_right in (
            ("weight_negative", left.weight.lt(0), right.weight.lt(0)),
            ("weight_missing", left.weight.isna(), right.weight.isna()),
            ("market_missing", left.market_index.isna(), right.market_index.isna()),
        ):
            p, q = mask_left.mean(), mask_right.mean()
            categories.append(
                {
                    "comparison": name,
                    "feature": feature,
                    "category": "true",
                    "ref_pct": 100 * p,
                    "cmp_pct": 100 * q,
                    "change_pp": 100 * (q - p),
                }
            )
    for name, frame in (
        ("selection", reference),
        ("holdout_features", holdout),
        ("final_features", final),
    ):
        for month, rows in frame.groupby(frame.date.dt.strftime("%Y-%m")):
            daily = rows.groupby("date").market_index.agg(["count", "median"])
            months.append(
                {
                    "period": name,
                    "month": month,
                    "rows": len(rows),
                    "market_q10": rows.market_index.quantile(0.1),
                    "market_median": rows.market_index.median(),
                    "market_q90": rows.market_index.quantile(0.9),
                    "distance_median": rows.distance.median(),
                    "days": len(daily),
                    "all_missing_market_days": int(daily["count"].eq(0).sum()),
                    "min_daily_market_count": int(daily["count"].min()),
                }
            )
    return pd.DataFrame(numeric_rows), pd.DataFrame(categories), pd.DataFrame(months)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection, holdout, final = load_analysis_data(args.data_dir)
    print(
        f"Selection labels: {len(selection):,}; holdout features only: {len(holdout):,}; final features only: {len(final):,}",
        flush=True,
    )
    tables = {"distance_economics": price_distance(selection)}
    tables["monthly_cost_coefficients"], tables["monthly_associations"] = (
        monthly_structure(selection)
    )
    tables["numeric_shift"], tables["category_shift"], tables["monthly_market"] = (
        shift_tables(selection, holdout, final)
    )
    (
        tables["unseen_cities"],
        tables["route_coverage"],
        tables["distance_by_city_coverage"],
        geography,
        known,
    ) = geographic_coverage(selection, holdout, final)
    tables["known_city_coordinates"] = known
    tables["diagnostic_metrics"], oof = temporal_experiments(selection)
    tables["city_stress_metrics"], stress = city_stress(selection)
    august = selection.loc[selection.date.dt.month.eq(8)]
    pre_august = selection.loc[selection.date.dt.month.lt(8)]
    # The random stress set happened to be interior. Withhold the eight outer
    # vertices of the supplied Jan–July coordinate hull to test extrapolation.
    pre_august_cities = (
        city_coordinates(pre_august).sort_values("city").reset_index(drop=True)
    )
    hull = ConvexHull(pre_august_cities[["lon", "lat"]].to_numpy())
    peripheral = pre_august_cities.iloc[hull.vertices].city.tolist()
    if len(peripheral) != 8:
        raise ValueError(
            "Expected eight peripheral cities in the supplied development geometry."
        )
    tables["peripheral_stress_metrics"], peripheral_stress = city_stress(
        selection, peripheral
    )
    for name, info in (
        ("stress_unseen_cities", stress),
        ("peripheral_unseen_cities", peripheral_stress),
    ):
        stress_training = pre_august.loc[
            ~pre_august.pickup.isin(info["held_cities"])
            & ~pre_august.delivery.isin(info["held_cities"])
        ]
        tables[name] = nearest_city_table(
            city_coordinates(stress_training), city_coordinates(august), august
        )
    tables.update(outlier_summary(selection, oof))
    (
        tables["weight_residuals"],
        tables["weekday_residuals"],
        tables["market_interactions"],
    ) = weight_calendar_market(oof)
    (
        tables["city_residuals"],
        tables["reverse_lane_residuals"],
        tables["city_market_regimes"],
        directional,
    ) = directional_pricing(oof)
    (
        tables["diagnostic_distance_errors"],
        tables["diagnostic_weight_errors"],
        tables["diagnostic_tail_errors"],
    ) = diagnostic_segments(oof)
    december = december_support(args.data_dir, selection, final)
    boundaries = []
    for period, frame in (
        ("selection", selection),
        ("holdout_features", holdout),
        ("final_features", final),
    ):
        weight = frame.weight.abs()
        boundaries.append(
            {
                "period": period,
                "observed_rows": int(weight.notna().sum()),
                "abs_weight_min": weight.min(),
                "abs_weight_max": weight.max(),
                "at_5000": int(weight.eq(5000).sum()),
                "at_47500": int(weight.eq(47500).sum()),
            }
        )
    tables["weight_boundaries"] = pd.DataFrame(boundaries)
    runtimes = []
    for name in (
        "diagnostic_metrics",
        "city_stress_metrics",
        "peripheral_stress_metrics",
    ):
        table = tables[name]
        fitted = table.loc[table.fit_predict_seconds.notna()].copy()
        if "fold" not in fitted:
            fitted["fold"] = "2025-08"
        runtimes.append(
            fitted[["model", "fold", "train_rows", "fit_predict_seconds"]]
            .drop_duplicates()
            .assign(scope=name)
        )
        tables[name] = table.drop(columns="fit_predict_seconds")
    pd.concat(runtimes, ignore_index=True).to_csv(
        args.output_dir / "diagnostic_runtimes.csv", index=False
    )
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    summary = {
        "scope": {
            "selection_rows": len(selection),
            "selection_end": str(selection.date.max().date()),
            "holdout_feature_rows": len(holdout),
            "final_feature_rows": len(final),
            "oof_rows": len(oof),
            "selection_high_rpm_rows": int(selection.rpm.gt(5).sum()),
            "selection_low_rpm_rows": int(selection.rpm.lt(0.5).sum()),
        },
        "geography": geography,
        "city_stress": stress,
        "peripheral_stress": peripheral_stress,
        "directional_pricing": directional,
        "december_support": december,
        "diagnostic_configuration": {
            "feature_sets": FEATURES,
            "huber": HUBER_PARAMS,
            "tree": TREE_PARAMS,
            "ols": "LinearRegression on standardized features",
            "equipment_rpm": "Training equipment median RPM times distance",
            "trim_diagnostic_training_rpm_range": [0.5, 5],
            "fold_evaluation_months": ["2025-05", "2025-06", "2025-07", "2025-08"],
        },
        "assumptions": {
            "seed": 42,
            "market": "unlabeled same-day median within each feature batch; train fallback",
            "holdout_labels": "not read",
            "fits": "temporary diagnostics, no serialized models or final predictions",
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    from src.phase2_figures import render_figures

    render_figures(tables, args.output_dir / "figures")
    print(
        f"Saved {len(tables)} statistical tables, runtime log, summary and figures to {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
