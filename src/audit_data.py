"""Reproduce Phase 1 descriptive audits and validate original input contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def city_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [
            frame[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            frame[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={
                    "delivery": "city",
                    "delivery_lat": "lat",
                    "delivery_lon": "lon",
                }
            ),
        ],
        ignore_index=True,
    ).drop_duplicates()


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2
    a += np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.7613 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def dataset_summary(frame: pd.DataFrame) -> dict:
    weight_negative = frame.loc[frame.weight < 0, "weight"]
    daily_market = frame.groupby("date").market_index.agg(
        ["count", "mean", "median", "std"]
    )
    coord = city_coordinates(frame)
    direct = haversine(
        frame.pickup_lat, frame.pickup_lon, frame.delivery_lat, frame.delivery_lon
    )
    circuity = frame.distance / np.maximum(direct, 1.0)
    return {
        "rows": len(frame),
        "columns": list(frame.columns),
        "date_min": str(frame.date.min().date()),
        "date_max": str(frame.date.max().date()),
        "distinct_dates": frame.date.nunique(),
        "missing_dates": len(
            pd.date_range(frame.date.min(), frame.date.max()).difference(
                frame.date.unique()
            )
        ),
        "rows_by_month": frame.groupby(frame.date.dt.strftime("%Y-%m"))
        .size()
        .to_dict(),
        "missing_by_column": frame.isna().sum().to_dict(),
        "duplicate_ids": frame.load_id.duplicated().sum(),
        "duplicate_rows": frame.duplicated().sum(),
        "duplicate_feature_rows": frame.drop(
            columns=["load_id", "posted_rate"], errors="ignore"
        )
        .duplicated()
        .sum(),
        "cities_union": coord.city.nunique(),
        "pickup_cities": frame.pickup.nunique(),
        "delivery_cities": frame.delivery.nunique(),
        "cities_with_multiple_coordinate_pairs": coord.groupby("city")
        .size()
        .gt(1)
        .sum(),
        "coordinate_missing_values": coord[["lat", "lon"]].isna().sum().to_dict(),
        "coordinate_out_of_range_rows": (
            ~coord.lat.between(-90, 90) | ~coord.lon.between(-180, 180)
        ).sum(),
        "nonpositive_distance": frame.distance.le(0).sum(),
        "distance_min": frame.distance.min(),
        "distance_max": frame.distance.max(),
        "same_city_rows": frame.pickup.eq(frame.delivery).sum(),
        "distance_less_than_haversine_rows": (frame.distance < direct).sum(),
        "circuity_quantiles": pd.Series(circuity)
        .quantile([0, 0.01, 0.5, 0.99, 1])
        .to_dict(),
        "negative_weight_count": len(weight_negative),
        "negative_weight_min": weight_negative.min(),
        "negative_weight_max": weight_negative.max(),
        "zero_weight_count": frame.weight.eq(0).sum(),
        "market_median": frame.market_index.median(),
        "market_daily_std_mean": daily_market["std"].mean(),
        "market_daily_std_median": daily_market["std"].median(),
        "market_days_all_missing": daily_market["count"].eq(0).sum(),
        "quote_mean": frame.quote_signal.mean(),
        "quote_std": frame.quote_signal.std(),
        "quote_distance_corr": frame.quote_signal.corr(frame.distance),
        "equipment_counts": frame.equipment.value_counts().to_dict(),
    }


def quote_audit(frame: pd.DataFrame, dataset: str) -> list[dict]:
    rows = []
    for month, group in frame.groupby(frame.date.dt.strftime("%Y-%m")):
        row = {
            "dataset": dataset,
            "month": month,
            "rows": len(group),
            "quote_mean": group.quote_signal.mean(),
            "quote_std": group.quote_signal.std(),
            "quote_distance_corr": group.quote_signal.corr(group.distance),
        }
        if "posted_rate" in group:
            rpm = group.posted_rate / group.distance
            row["quote_rpm_pearson"] = group.quote_signal.corr(rpm)
            row["median_abs_quote_minus_rpm"] = (
                (group.quote_signal - rpm).abs().median()
            )
            # The planning documents' stronger correlations match this filter.
            keep = rpm.le(5)
            row["rpm_le5_rows"] = int(keep.sum())
            row["quote_rpm_pearson_rpm_le5"] = group.quote_signal[keep].corr(rpm[keep])
        rows.append(row)
    return rows


def main() -> None:
    train = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    validation = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(ROOT / "validation-predictions-template.csv")
    december = pd.read_csv(ROOT / "december-chart-inputs.csv", parse_dates=["date"])
    assert list(train.columns) == list(validation.columns) + ["posted_rate"]
    assert train.load_id.is_unique and validation.load_id.is_unique
    assert train.load_id.notna().all() and validation.load_id.notna().all()
    assert set(train.load_id).isdisjoint(validation.load_id)
    assert train.date.max() < validation.date.min()
    assert train.posted_rate.gt(0).all() and np.isfinite(train.posted_rate).all()
    for frame in (train, validation):
        assert frame.date.notna().all()
        assert frame.distance.gt(0).all() and np.isfinite(frame.distance).all()
        assert frame[["pickup", "delivery", "equipment"]].notna().all().all()
    assert set(validation.load_id) == score.EXPECTED_IDS
    assert template.load_id.tolist() == validation.load_id.tolist()
    assert template.predicted_rate.isna().all() and december.predicted_rate.isna().all()

    # In-memory positive sentinels exercise the original scorer's input contracts.
    # They are never persisted as predictions or used to create a chart.
    score.validate_predictions(template.assign(predicted_rate=1.0))
    score.validate_december(december.assign(predicted_rate=1.0))

    train_cities = city_coordinates(train)
    val_cities = city_coordinates(validation)
    combined_cities = pd.concat([train_cities, val_cities]).drop_duplicates()
    unseen = sorted(set(val_cities.city) - set(train_cities.city))
    unseen_pickup = validation.pickup.isin(unseen)
    unseen_delivery = validation.delivery.isin(unseen)
    fixed_cities = train_cities[train_cities.city.isin(["Lexington", "Fort Wayne"])]
    pair = train_cities.set_index("city").loc[["New Orleans", "Shreveport"]]
    pair_direct = haversine(*pair.loc["New Orleans"], *pair.loc["Shreveport"])
    pair_loads = train.loc[
        (train.pickup.eq("New Orleans") & train.delivery.eq("Shreveport"))
        | (train.pickup.eq("Shreveport") & train.delivery.eq("New Orleans"))
    ]

    rpm = train.posted_rate / train.distance
    daily = (
        train.assign(rpm=rpm)
        .groupby("date")
        .agg(
            rows=("load_id", "size"),
            market_mean=("market_index", "mean"),
            market_median=("market_index", "median"),
            market_std=("market_index", "std"),
            rpm_mean=("rpm", "mean"),
            rpm_median=("rpm", "median"),
        )
    )
    # Prior documents do not define "clean RPM". Report transparent variants.
    for label, mask in {
        "rpm_mean_le5": rpm.le(5),
        "rpm_mean_0p5_to5": rpm.between(0.5, 5),
        "rpm_mean_1_to4": rpm.between(1, 4),
    }.items():
        daily[label] = train.loc[mask].assign(rpm=rpm[mask]).groupby("date").rpm.mean()
    daily_corr = {
        column: daily.market_mean.corr(daily[column])
        for column in daily.columns
        if column.startswith("rpm_")
    }
    weekday = daily.groupby(daily.index.day_name())[
        ["market_mean", "rpm_mean", "rpm_median"]
    ].mean()
    val_daily = validation.groupby("date").market_index.agg(
        ["count", "mean", "median", "std"]
    )
    december_daily = val_daily.loc[val_daily.index.month == 12]

    summary = {
        "train": dataset_summary(train),
        "validation": dataset_summary(validation),
        "template": {
            "rows": len(template),
            "columns": list(template.columns),
            "unique_ids": template.load_id.nunique(),
            "blank_predictions": template.predicted_rate.isna().sum(),
            "first_id": template.load_id.iloc[0],
            "last_id": template.load_id.iloc[-1],
            "same_id_order_as_validation": True,
        },
        "december": {
            "rows": len(december),
            "columns": list(december.columns),
            "date_min": str(december.date.min().date()),
            "date_max": str(december.date.max().date()),
            "constant_features": december.drop(columns=["date", "predicted_rate"])
            .iloc[0]
            .to_dict(),
            "blank_predictions": december.predicted_rate.isna().sum(),
            "training_city_coordinates": fixed_cities.to_dict(orient="records"),
            "days_with_observed_validation_market_index": int(
                december_daily["count"].gt(0).sum()
            ),
            "min_observed_market_rows_per_day": december_daily["count"].min(),
        },
        "cross_dataset": {
            "unseen_cities": unseen,
            "unseen_pickup_rows": unseen_pickup.sum(),
            "unseen_delivery_rows": unseen_delivery.sum(),
            "either_unseen_rows": (unseen_pickup | unseen_delivery).sum(),
            "both_unseen_rows": (unseen_pickup & unseen_delivery).sum(),
            "cities_with_multiple_coordinate_pairs": combined_cities.groupby("city")
            .size()
            .gt(1)
            .sum(),
            "new_orleans_shreveport_haversine_miles": pair_direct,
            "new_orleans_shreveport_load_count": len(pair_loads),
            "new_orleans_shreveport_reported_distance_values": sorted(
                pair_loads.distance.unique().tolist()
            ),
        },
        "target": {
            "posted_rate_quantiles": train.posted_rate.quantile(
                [0, 0.01, 0.5, 0.99, 1]
            ).to_dict(),
            "rpm_quantiles": rpm.quantile([0, 0.01, 0.5, 0.99, 1]).to_dict(),
            "rpm_gt5_count": rpm.gt(5).sum(),
            "rpm_gt5_fraction": rpm.gt(5).mean(),
            "rpm_lt0p5_count": rpm.lt(0.5).sum(),
            "log_rate_quantiles": np.log(train.posted_rate)
            .quantile([0, 0.01, 0.5, 0.99, 1])
            .to_dict(),
            "daily_market_mean_rpm_correlations": daily_corr,
            "raw_rpm_numeric_feature_correlations": train.select_dtypes(
                include="number"
            )
            .assign(rpm=rpm)
            .corr()
            .rpm.to_dict(),
        },
        "scorer_contract_test": "passed with in-memory sentinels only; no predictions or chart written",
    }

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "phase1_data_audit.json").open("w") as file:
        json.dump(
            summary, file, indent=2, default=lambda value: value.item(), allow_nan=False
        )
        file.write("\n")
    pd.DataFrame(
        quote_audit(train, "train") + quote_audit(validation, "validation")
    ).to_csv(RESULTS / "phase1_quote_monthly.csv", index=False)
    equipment_summary = (
        pd.concat(
            [
                train.assign(dataset="train", month=train.date.dt.strftime("%Y-%m")),
                validation.assign(
                    dataset="validation", month=validation.date.dt.strftime("%Y-%m")
                ),
            ]
        )
        .groupby(["dataset", "month", "equipment"])
        .quote_signal.agg(["count", "mean", "std"])
    )
    equipment_summary.to_csv(RESULTS / "phase1_quote_equipment.csv")
    daily.to_csv(RESULTS / "phase1_train_daily.csv")
    weekday.to_csv(RESULTS / "phase1_train_weekday.csv")
    val_daily.to_csv(RESULTS / "phase1_validation_market_daily.csv")
    print("Phase 1 dataset and scorer input-contract checks passed.")
    print(f"Wrote six diagnostic files to {RESULTS.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
