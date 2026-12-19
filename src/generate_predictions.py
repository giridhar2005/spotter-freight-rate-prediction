"""Generate the frozen assessment predictions without modifying supplied inputs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import fit_frozen_candidate
from src.phase4_evaluate import FROZEN
from src.phase45_readiness import inference_preflight

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
SUMMARY = ROOT / "results/phase5/prediction_summary.json"
VALIDATION_DATES = pd.date_range("2025-11-01", "2025-12-31", freq="D")
DECEMBER_DATES = pd.date_range("2025-12-01", "2025-12-31", freq="D")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rate_summary(frame: pd.DataFrame, rates: np.ndarray) -> dict:
    rates = np.asarray(rates, dtype=float)
    rpm = rates / frame.distance.to_numpy(dtype=float)
    return {
        "count": len(rates),
        "min": float(np.min(rates)),
        "p01": float(np.quantile(rates, 0.01)),
        "p25": float(np.quantile(rates, 0.25)),
        "median": float(np.median(rates)),
        "p75": float(np.quantile(rates, 0.75)),
        "p99": float(np.quantile(rates, 0.99)),
        "max": float(np.max(rates)),
        "mean": float(np.mean(rates)),
        "rpm_gt_5_count": int(np.sum(rpm > 5)),
        "rpm_lt_0p5_count": int(np.sum(rpm < 0.5)),
    }


def generate() -> dict:
    started = time.perf_counter()
    training = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    validation = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(ROOT / "validation-predictions-template.csv")
    chart = pd.read_csv(ROOT / "december-chart-inputs.csv", parse_dates=["date"])

    if len(training) != 48_000 or training.date.max() != pd.Timestamp("2025-10-31"):
        raise ValueError(
            "Expected all 48,000 labeled January–October development rows."
        )
    if len(validation) != 12_000 or not validation.date.isin(VALIDATION_DATES).all():
        raise ValueError(
            "Validation inputs differ from the documented November–December batch."
        )
    if template.columns.tolist() != ["load_id", "predicted_rate"]:
        raise ValueError("Prediction template schema changed.")
    if not validation.load_id.reset_index(drop=True).equals(
        template.load_id.reset_index(drop=True)
    ):
        raise ValueError(
            "Template IDs/order differ from the supplied validation input."
        )
    if (
        chart.columns.tolist()
        != [
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "weight",
            "date",
            "predicted_rate",
        ]
        or len(chart) != 31
        or set(chart.date) != set(DECEMBER_DATES)
    ):
        raise ValueError("December chart input schema or date coverage changed.")

    model = fit_frozen_candidate(training, FROZEN)
    # Keep this complete unlabeled context immutable and pass the same object to
    # every validation and chart prediction call. The pipeline aggregates by date.
    market_context = validation[["load_id", "date", "market_index"]].copy(deep=True)
    validation_rates, geography = inference_preflight(
        model, validation, market_context, template.load_id
    )
    if not np.isfinite(validation_rates).all() or (validation_rates <= 0).any():
        raise ValueError("Validation predictions must be positive and finite.")

    coordinates = model.components[0].features.coordinates
    chart_features = chart.drop(columns="predicted_rate").copy()
    for side in ("pickup", "delivery"):
        if not chart_features[side].isin(coordinates.index).all():
            raise ValueError(
                f"Chart contains a city without fit-time coordinates: {side}."
            )
        for axis in ("lat", "lon"):
            chart_features[f"{side}_{axis}"] = chart_features[side].map(
                coordinates[axis]
            )
    chart_rates = model.predict(chart_features, market_context=market_context)
    if not np.isfinite(chart_rates).all() or (chart_rates <= 0).any():
        raise ValueError("December predictions must be positive and finite.")

    validation_output = template.copy()
    validation_output["predicted_rate"] = validation_rates
    chart_output = chart.copy()
    chart_output["predicted_rate"] = chart_rates
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    validation_path = OUTPUTS / "validation_predictions.csv"
    chart_path = OUTPUTS / "december_chart_inputs.csv"
    validation_output.to_csv(validation_path, index=False, float_format="%.12g")
    chart_output.to_csv(chart_path, index=False, float_format="%.12g")

    unseen = validation.pickup.isin(
        geography["unseen_cities"]
    ) | validation.delivery.isin(geography["unseen_cities"])
    payload = {
        "model": "frozen 50/50 economic blend",
        "frozen_config_sha256": sha256(FROZEN),
        "training_rows": len(training),
        "training_date_range": [
            str(training.date.min().date()),
            str(training.date.max().date()),
        ],
        "validation_rows": len(validation_output),
        "validation_rate_summary": rate_summary(validation, validation_rates),
        "seen_city_loads": int((~unseen).sum()),
        "unseen_city_loads": int(unseen.sum()),
        "unseen_cities": geography["unseen_cities"],
        "out_of_hull_endpoint_count": geography[
            "endpoint_coordinates_outside_training_hull"
        ],
        "market_context": {
            "rows": len(market_context),
            "observed_dates": int(
                market_context.groupby(market_context.date.dt.normalize())
                .market_index.median()
                .notna()
                .sum()
            ),
            "assumption": "complete retrospective unlabeled validation batch; same-day median and strictly prior-date lag",
        },
        "december_rows": len(chart_output),
        "december_dates": [
            str(chart_output.date.min().date()),
            str(chart_output.date.max().date()),
        ],
        "december_rate_summary": rate_summary(chart_features, chart_rates),
        "prediction_files": {
            validation_path.name: sha256(validation_path),
            chart_path.name: sha256(chart_path),
        },
        "holdout_accuracy_claimed": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    SUMMARY.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2, allow_nan=False))
