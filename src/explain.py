"""Exact additive dollar explanations for the frozen economic blend."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    CALENDAR,
    COST,
    CURVE,
    GEO,
    GEO_CURVE,
    MARKET,
    MARKET_LAG,
    WEIGHT,
)

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "distance_equipment": COST + CURVE,
    "weight": WEIGHT,
    "calendar": CALENDAR,
    "market": MARKET + MARKET_LAG,
    "geography": GEO + GEO_CURVE,
}
TERMS = ["reference", *GROUPS, "positive_price_floor"]


def _check_sum(actual, expected):
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-6):
        raise ValueError("Dollar contributions do not reconcile with the prediction.")


def grouped_terms(pipeline: Pipeline, design: pd.DataFrame) -> pd.DataFrame:
    """Decompose a direct-dollar linear pipeline at its fitted scaler mean.

    Interactions are assigned to one documented group, not split between
    inputs. The reference is a mathematical intercept, not a fixed cost.
    """
    if not isinstance(pipeline, Pipeline) or len(pipeline.steps) != 2:
        raise ValueError("Expected a two-step economic linear pipeline.")
    scaler, regressor = (step for _, step in pipeline.steps)
    if not isinstance(scaler, StandardScaler) or not isinstance(
        regressor, (LinearRegression, HuberRegressor)
    ):
        raise ValueError("Only StandardScaler followed by OLS or Huber is supported.")
    grouped_columns = [column for columns in GROUPS.values() for column in columns]
    if (
        not design.columns.is_unique
        or len(grouped_columns) != len(set(grouped_columns))
        or not set(design.columns).issubset(grouped_columns)
    ):
        raise ValueError("Every modeled feature must belong to exactly one group.")

    scaled = scaler.transform(design)
    contributions = pd.DataFrame(
        scaled * regressor.coef_, columns=design.columns, index=design.index
    )
    raw = pipeline.predict(design)
    if not np.isfinite(contributions.to_numpy()).all() or not np.isfinite(raw).all():
        raise ValueError("Cannot explain a nonfinite prediction.")

    terms = pd.DataFrame({"reference": regressor.intercept_}, index=design.index)
    for group, columns in GROUPS.items():
        terms[group] = contributions.reindex(columns=columns, fill_value=0).sum(axis=1)
    _check_sum(terms.sum(axis=1), raw)
    terms["positive_price_floor"] = np.maximum(1.0 - raw, 0.0)
    return terms


def explain_candidate(candidate, frame, *, market_context=None) -> pd.DataFrame:
    """Use the fitted production feature pipeline and immutable batch context.

    Each component is decomposed before its own output floor and then
    averaged with the same normalized weights as production inference.
    """
    from src.models import columns_for

    if not candidate.components or any(
        component.spec.family not in ("ols", "huber")
        or component.spec.target != "rate"
        or component.spec.diagnostic_quote
        or component.baseline is not None
        for component in candidate.components
    ):
        raise ValueError("Only direct-dollar economic components can be explained.")
    if market_context is None and any(
        component.spec.use_market for component in candidate.components
    ):
        raise ValueError("Supply the complete unlabeled market context.")

    prediction = candidate.predict(frame, market_context=market_context)
    # Match the production handling of nonunique DataFrame indices.
    if not frame.index.is_unique:
        frame = frame.reset_index(drop=True)
    if market_context is not None and not market_context.index.is_unique:
        market_context = market_context.reset_index(drop=True)

    components = []
    for component in candidate.components:
        design = component.design(frame, market_context)[columns_for(component.spec)]
        components.append(grouped_terms(component.estimator, design).to_numpy())
    combined = np.average(components, axis=0, weights=candidate.weights)
    result = pd.DataFrame(combined, columns=TERMS, index=frame.index)
    _check_sum(result.sum(axis=1), prediction)
    result["predicted_rate"] = prediction
    return result


def main():
    """Explain one published validation prediction using the local input files."""
    from src.models import fit_frozen_candidate

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("load_id", help="Validation load ID, e.g. TE-000001")
    args = parser.parse_args()

    config = ROOT / "results/phase3/frozen_candidate.json"
    summary = json.loads((ROOT / "results/phase5/prediction_summary.json").read_text())
    if (
        hashlib.sha256(config.read_bytes()).hexdigest()
        != summary["frozen_config_sha256"]
    ):
        raise ValueError("Frozen candidate configuration has changed.")

    training = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    validation = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
    if (
        len(training) != summary["training_rows"]
        or len(validation) != summary["validation_rows"]
    ):
        raise ValueError("Use the original complete assessment datasets.")
    row = validation.loc[validation.load_id.eq(args.load_id)]
    if len(row) != 1:
        parser.error("load_id must identify exactly one validation load.")

    model = fit_frozen_candidate(training, config)
    context = validation[["load_id", "date", "market_index"]].copy()
    explanation = explain_candidate(model, row, market_context=context).iloc[0]

    saved = pd.read_csv(ROOT / "outputs/validation_predictions.csv")
    published = saved.loc[saved.load_id.eq(args.load_id), "predicted_rate"]
    if len(published) != 1 or not np.isclose(
        explanation.predicted_rate, published.iloc[0], rtol=1e-8, atol=1e-5
    ):
        raise ValueError("Recomputed prediction differs from the published value.")

    print(f"Load {args.load_id} | USD per load | retrospective batch context")
    for name in TERMS:
        print(f"{name.replace('_', ' ').capitalize():25s} {explanation[name]:+12.2f}")
    print(f"{'Predicted rate':25s} {explanation.predicted_rate:12.2f}")
    print("Verified against the published prediction; displayed values are rounded.")
    print("Reference and contributions describe the model, not causal effects.")


if __name__ == "__main__":
    main()
