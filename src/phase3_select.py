"""Consolidate replayed diagnostics and freeze the selected economic blend."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import HUBER_PARAMS, columns_for
from src.phase3_experiments import (
    REGISTRY,
    ROOT,
    comparison_splits,
    evaluate_predictions,
    read_selection,
)

PRIMARY = "economic_ols_market_lag_spatial"
COMPLEMENT = "economic_huber_market_recent"
PHYSICAL_EXPERT = "lgb_residual_mae_market_physical"
BLEND = "economic_blend"
GATE = "city_gate_diagnostic"


def load_run(directory: Path):
    config = json.loads((directory / "configuration.json").read_text())
    failures = json.loads((directory / "failures.json").read_text())
    if failures:
        raise ValueError(f"Replay has failed configurations: {directory}")
    metrics = pd.read_csv(directory / "metrics.csv", float_precision="round_trip")
    fits = pd.read_csv(directory / "fit_details.csv", float_precision="round_trip")
    predictions = pd.read_csv(
        directory / "private_oof.csv", float_precision="round_trip"
    ).set_index(["split", "load_id"])
    if predictions.index.has_duplicates:
        raise ValueError("Duplicate evaluation identities.")
    return config, metrics, fits, predictions


def compare_replay(replay: Path, originals: list[Path], *, extended=False):
    config, metrics, fits, predictions = load_run(replay)
    checked = set()
    max_difference = 0.0
    exactly_equal = True
    prediction_cells = 0
    for path in originals:
        old_config, old_metrics, old_fits, old_predictions = load_run(path)
        # An extended original contains extra May–July stress cases. Standard
        # replay compares its shared splits; extended replay checks all of them.
        common_index = old_predictions.index.intersection(predictions.index, sort=False)
        if not (
            len(common_index) == len(old_predictions)
            if extended
            else len(common_index) == len(predictions)
        ):
            raise ValueError(f"Missing replay evaluation rows: {path}")
        common_splits = set(common_index.get_level_values("split"))
        for split in common_splits:
            if (
                config["split_membership"][split]
                != old_config["split_membership"][split]
            ):
                raise ValueError(f"Split membership changed in {path}: {split}")
        for model in old_predictions.columns:
            if model not in predictions:
                raise ValueError(f"Missing replay candidate {model}")
            old = old_predictions.loc[common_index, model].to_numpy()
            new = predictions.loc[common_index, model].to_numpy()
            np.testing.assert_allclose(old, new, rtol=1e-10, atol=1e-7)
            max_difference = max(max_difference, float(np.max(np.abs(old - new))))
            exactly_equal &= np.array_equal(old, new)
            prediction_cells += len(old)
            checked.add(model)
            for old_table, new_table, keys in (
                (old_metrics, metrics, ["model", "split", "subset"]),
                (old_fits, fits, ["model", "split"]),
            ):
                scopes = common_splits | {"pooled"}
                left = (
                    old_table[old_table.model.eq(model) & old_table.split.isin(scopes)]
                    .set_index(keys)
                    .sort_index()
                )
                right = (
                    new_table[new_table.model.eq(model) & new_table.split.isin(scopes)]
                    .set_index(keys)
                    .sort_index()
                )
                # Later targeted experiments added correction-row counts to fit
                # metadata. All previously recorded fields must still reproduce.
                common_columns = left.columns.intersection(right.columns)
                pd.testing.assert_frame_equal(
                    left[common_columns],
                    right[common_columns],
                    check_dtype=False,
                    rtol=1e-10,
                    atol=1e-7,
                )
    if checked != set(predictions.columns):
        raise ValueError(
            "Replay includes configurations not verified against an earlier run."
        )
    return {
        "configurations_checked": len(checked),
        "prediction_cells_compared": prediction_cells,
        "exact_numeric_equality": bool(exactly_equal),
        "max_absolute_prediction_difference": max_difference,
        "metrics_and_iteration_metadata_match": True,
        "original_runs": [path.name for path in originals],
    }


def evaluate_composites(selection, predictions, *, extended=False):
    splits = comparison_splits(selection, extended_stress=extended)
    if BLEND in predictions or GATE in predictions:
        raise ValueError("Composite names must be unique.")
    blend, gate, activations = {}, {}, {}
    for split in splits:
        frame = predictions.loc[split.name].loc[split.evaluation.load_id]
        known = set(split.train.pickup) | set(split.train.delivery)
        unseen = ~split.evaluation.pickup.isin(known) | ~split.evaluation.delivery.isin(
            known
        )
        blend[split.name] = 0.5 * (
            frame[PRIMARY].to_numpy() + frame[COMPLEMENT].to_numpy()
        )
        gate[split.name] = np.where(unseen, frame[PHYSICAL_EXPERT], frame[PRIMARY])
        activations[split.name] = int(unseen.sum())
    metrics = pd.DataFrame(
        evaluate_predictions(BLEND, splits, blend)
        + evaluate_predictions(GATE, splits, gate)
    )
    return metrics, activations


def compact_comparison(metrics):
    pooled = metrics.loc[
        metrics.split.eq("pooled") & metrics.subset.eq("all")
    ].set_index("model")
    selected = pooled[
        [
            "mae",
            "rmse",
            "typical_mae",
            "typical_rmse",
            "mape_pct",
            "smape_pct",
            "median_ae",
            "mean_signed_error",
        ]
    ].copy()
    for month in ("2025-05", "2025-06", "2025-07", "2025-08"):
        selected[f"{month}_mae"] = (
            metrics.loc[metrics.split.eq(month) & metrics.subset.eq("all")]
            .set_index("model")
            .mae
        )
    for scope in ("interior", "peripheral"):
        for subsection in ("held", "seen"):
            selected[f"{scope}_{subsection}_mae"] = (
                metrics.loc[metrics.split.eq(scope) & metrics.subset.eq(subsection)]
                .set_index("model")
                .mae
            )
    selected["diagnostic_only"] = [
        name == GATE or (name in REGISTRY and REGISTRY[name].diagnostic_quote)
        for name in selected.index
    ]
    return selected.sort_values("mae").reset_index()


def held_history_summary(history):
    held = history[history.subset.eq("held")].copy()
    # The two masks can include the same load; these are paired evaluation
    # instances, not statistically independent observations.
    held["absolute_error"] = held.mae * held.rows
    held["squared_error"] = held.rmse**2 * held.rows
    held["typical_abs_error"] = held.typical_mae * held.typical_rows
    totals = held.groupby("model")[
        ["rows", "typical_rows", "absolute_error", "squared_error", "typical_abs_error"]
    ].sum()
    totals["mae"] = totals.absolute_error / totals.rows
    totals["rmse"] = np.sqrt(totals.squared_error / totals.rows)
    totals["typical_mae"] = totals.typical_abs_error / totals.typical_rows
    return (
        totals[["rows", "typical_rows", "mae", "rmse", "typical_mae"]]
        .sort_values("mae")
        .reset_index()
    )


def freeze_candidate(directory: Path, comparison, history):
    scores = comparison.set_index("model")
    geo = history.set_index("model")
    components = [REGISTRY[PRIMARY], REGISTRY[COMPLEMENT]]
    if any(spec.diagnostic_quote for spec in components):
        raise ValueError("Cannot freeze quote-signal variants.")
    # The equal average was motivated by different monthly biases and
    # complementary spatial performance. It is fixed, never optimized by a
    # weight search, and improves both pooled MAE and historical stress MAE.
    if not (
        scores.loc[BLEND, "mae"] < scores.loc[PRIMARY, "mae"]
        and geo.loc[BLEND, "mae"] < geo.loc[PRIMARY, "mae"]
        and geo.loc[BLEND, "mae"] < geo.loc[COMPLEMENT, "mae"]
        and scores.loc[BLEND, "mae"]
        <= comparison.loc[~comparison.diagnostic_only, "mae"].min()
    ):
        raise ValueError("The fixed blend did not reproduce its selection benefit.")
    candidate = {
        "name": BLEND,
        "strategy": "fixed_weight_average",
        "weights": [0.5, 0.5],
        "components": [asdict(spec) for spec in components],
        "columns": {spec.name: columns_for(spec) for spec in components},
        "training": {
            "all_original_targets": True,
            "economic_ols": "StandardScaler + LinearRegression",
            "economic_huber": HUBER_PARAMS,
            "recency": "45-day exponential half-life for the Huber fit only",
            "market_context": "Observed same-day median; prior-seven-day mean of daily medians, strictly shifted by one day, for OLS only",
            "output": "Average component dollar predictions after positive $1 floor",
            "seed": 42,
            "threads": 2,
        },
        "selection": {
            "months": ["2025-05", "2025-06", "2025-07", "2025-08"],
            "pooled_mae": scores.loc[BLEND, "mae"],
            "typical_mae": scores.loc[BLEND, "typical_mae"],
            "rmse": scores.loc[BLEND, "rmse"],
            "extended_held_mae": geo.loc[BLEND, "mae"],
            "justification": "Small pooled MAE improvement and stronger repeated geographic stress performance with two cheap, interpretable economic fits. No weight search.",
            "holdout": "September–October reserved; configuration frozen before evaluation.",
        },
    }
    (directory / "frozen_candidate.json").write_text(
        json.dumps(candidate, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--history-replay", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase3")
    parser.add_argument(
        "--reference-replay",
        type=Path,
        nargs="+",
        help="Earlier complete selection run(s) to compare; defaults to the original staged runs.",
    )
    parser.add_argument(
        "--reference-history",
        type=Path,
        nargs="+",
        help="Earlier extended-stress run(s); defaults to the original finalist runs.",
    )
    args = parser.parse_args()
    cache = ROOT / ".cache" / "phase3"
    originals = [
        cache / name
        for name in (
            "core",
            "followup",
            "forward",
            "physics",
            "physical",
            "combined",
            "finalists",
        )
    ]
    verification = {
        "standard": compare_replay(args.replay, args.reference_replay or originals),
        "extended_stress": compare_replay(
            args.history_replay,
            args.reference_history or [cache / "gate_history", cache / "finalists"],
            extended=True,
        ),
        "runtime": "Measured durations vary; compared deterministic predictions, metrics, split hashes, and common fit metadata.",
    }
    configuration, metrics, fits, predictions = load_run(args.replay)
    history_config, history_metrics, history_fits, history_predictions = load_run(
        args.history_replay
    )
    selection = read_selection(ROOT / "train-test.csv")
    composites, activations = evaluate_composites(selection, predictions)
    historical_composites, historical_activations = evaluate_composites(
        selection, history_predictions, extended=True
    )
    metrics = pd.concat([metrics, composites], ignore_index=True)
    history = pd.concat([history_metrics, historical_composites], ignore_index=True)
    history = history.loc[
        ~history.split.str.startswith("2025-") & history.split.ne("pooled")
    ]
    comparison = compact_comparison(metrics)
    held_summary = held_history_summary(history)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "metrics": metrics,
        "comparison": comparison,
        "fit_details": fits,
        "runtimes": pd.read_csv(args.replay / "runtimes.csv"),
        "geographic_history": history,
        "geographic_history_summary": held_summary,
        "geographic_history_fit_details": history_fits,
        "geographic_history_runtimes": pd.read_csv(
            args.history_replay / "runtimes.csv"
        ),
    }
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    configuration.update(
        {
            "environment": {
                pkg: version(pkg)
                for pkg in ("numpy", "pandas", "scikit-learn", "catboost", "lightgbm")
            },
            "feature_columns": {
                spec.name: columns_for(spec) for spec in REGISTRY.values()
            },
            "tree_capacity": {
                "learning_rate": 0.05,
                "default_depth": 6,
                "residual_depth": 4,
                "catboost_l2_leaf_reg": 5,
                "lightgbm_reg_lambda": 3,
                "lightgbm_leaf_rows": {"direct": 30, "residual": 50},
                "threads": 2,
                "seed": 42,
            },
            "extended_split_membership": history_config["split_membership"],
            "ensemble": {"components": [PRIMARY, COMPLEMENT], "weights": [0.5, 0.5]},
            "rejected_gate": {
                "known_city_model": PRIMARY,
                "unseen_city_model": PHYSICAL_EXPERT,
                "activations": activations,
                "extended_activations": historical_activations,
            },
            "failed_configurations": [],
        }
    )
    (directory / "configuration.json").write_text(
        json.dumps(configuration, indent=2) + "\n"
    )
    freeze_candidate(directory, comparison, held_summary)
    verification["aggregate_sha256"] = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(directory.iterdir())
        if file.suffix in (".csv", ".json")
        and "runtime" not in file.name
        and file.name != "reproduction.json"
    }
    (directory / "reproduction.json").write_text(
        json.dumps(verification, indent=2) + "\n"
    )
    print(
        f"Replayed {verification['standard']['configurations_checked']} configurations and "
        f"{verification['extended_stress']['configurations_checked']} extended-stress finalists."
    )
    print(
        comparison.head(8)[
            [
                "model",
                "mae",
                "rmse",
                "typical_mae",
                "interior_held_mae",
                "peripheral_held_mae",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
