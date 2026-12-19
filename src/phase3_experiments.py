"""Run bounded production-model comparisons on the approved selection period."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.models import MAX_ITERATIONS, PATIENCE, ModelSpec, fit_model
from src.phase2_experiments import SELECTION_END, error_metrics, selection_folds

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "phase2" / "summary.json"

CORE = [
    ModelSpec("median_rpm", "median", use_market=False),
    ModelSpec("economic_ols_market", "ols"),
    ModelSpec("economic_ols_date", "ols", use_market=False),
    ModelSpec("economic_huber_market", "huber"),
    ModelSpec("economic_huber_date", "huber", use_market=False),
]
# A small factorial comparison of formulations and availability using identical
# features and outer splits. Tree capacity is fixed within each formulation.
for family, prefix in (("catboost", "cat"), ("lightgbm", "lgb")):
    for target, loss, market in (
        ("rate", "mae", True),
        ("rate", "rmse", True),
        ("rpm", "mae", True),
        ("log", "mae", True),
        ("rate", "mae", False),
        ("rpm", "mae", False),
        ("residual", "mae", True),
        ("residual_rpm", "mae", True),
        ("residual", "mae", False),
        ("residual_rpm", "mae", False),
    ):
        name = f"{prefix}_{target}_{loss}_{'market' if market else 'date'}"
        CORE.append(ModelSpec(name, family, target, market, loss))

REGISTRY = {spec.name: spec for spec in CORE}
# Follow-ups address the concrete calibration and residual results from the
# initial matrix. A single 45-day half-life avoids a recency grid search.
for base_name in (
    "economic_ols_market",
    "economic_ols_date",
    "economic_huber_market",
    "economic_huber_date",
):
    base = REGISTRY[base_name]
    spec = replace(base, name=f"{base_name}_recent", recency_days=45)
    REGISTRY[spec.name] = spec
for prefix in ("cat", "lgb"):
    base = REGISTRY[f"{prefix}_residual_mae_market"]
    for suffix, changes in (
        ("no_time", {"use_time": False}),
        ("recent", {"recency_days": 45}),
        ("compact", {"compact": True}),
        ("recent_base", {"base_recency_days": 45, "recency_days": 45}),
    ):
        spec = replace(base, name=f"{base.name}_{suffix}", **changes)
        REGISTRY[spec.name] = spec
    spec = replace(
        base, name=f"{prefix}_log_residual_mae_market", target="log_residual"
    )
    REGISTRY[spec.name] = spec
# The correction can instead learn genuinely forward residuals, addressing
# calibration drift that an in-sample residual fit may not represent.
for prefix in ("cat", "lgb"):
    for target in ("residual", "residual_rpm"):
        base = REGISTRY[f"{prefix}_{target}_mae_market"]
        spec = replace(base, name=f"{base.name}_forward", forward_residuals=True)
        REGISTRY[spec.name] = spec
for base_name in (
    "economic_ols_market",
    "economic_huber_market",
    "cat_residual_mae_market",
    "lgb_residual_mae_market",
):
    base = REGISTRY[base_name]
    spec = replace(base, name=f"{base_name}_lag", market_lag=True)
    REGISTRY[spec.name] = spec
for base_name in ("economic_ols_market", "economic_huber_market"):
    base = REGISTRY[base_name]
    spec = replace(base, name=f"{base_name}_spatial_curve", geo_curve=True)
    REGISTRY[spec.name] = spec
# Test a simpler stage-one price equation and let ML learn the residual
# contextual premiums rather than expecting it to correct a full economic fit.
REGISTRY["economic_physical_ols"] = ModelSpec(
    "economic_physical_ols", "ols", use_market=False, physical_base=True
)
for prefix in ("cat", "lgb"):
    for target in ("residual", "residual_rpm"):
        base = REGISTRY[f"{prefix}_{target}_mae_market"]
        spec = replace(base, name=f"{base.name}_physical", physical_base=True)
        REGISTRY[spec.name] = spec
# Both smooth spatial curvature and lagged context showed small independent
# gains; one combined economic formula evaluates their compatibility.
base = REGISTRY["economic_ols_market"]
spec = replace(
    base, name="economic_ols_market_lag_spatial", market_lag=True, geo_curve=True
)
REGISTRY[spec.name] = spec
base = REGISTRY["economic_huber_market_recent"]
spec = replace(base, name="economic_huber_market_recent_lag", market_lag=True)
REGISTRY[spec.name] = spec
# A matched final correction test uses the strongest smooth economic design.
for prefix in ("cat", "lgb"):
    base = REGISTRY[f"{prefix}_residual_mae_market"]
    spec = replace(
        base,
        name=f"{base.name}_lag_spatial",
        market_lag=True,
        geo_curve=True,
        compact=True,
    )
    REGISTRY[spec.name] = spec
base = REGISTRY["cat_rpm_mae_market"]
spec = replace(base, name=f"{base.name}_quote_diagnostic", diagnostic_quote=True)
REGISTRY[spec.name] = spec


@dataclass
class Split:
    name: str
    train: pd.DataFrame
    evaluation: pd.DataFrame
    held: np.ndarray | None = None
    cities: tuple[str, ...] = ()


def read_selection(path: Path, audit: Path = AUDIT) -> pd.DataFrame:
    """Load only the independently verified chronological selection prefix."""
    count = json.loads(audit.read_text())["scope"]["selection_rows"]
    selection = pd.read_csv(path, nrows=count, parse_dates=["date"])
    if (
        len(selection) != count
        or selection.date.max() >= SELECTION_END
        or selection.date.max() != pd.Timestamp("2025-08-31")
        or selection.date.min() != pd.Timestamp("2025-01-01")
        or not selection.date.is_monotonic_increasing
        or not selection.load_id.is_unique
    ):
        raise ValueError("Selection prefix differs from the Phase 2 verified data.")
    if (
        not np.isfinite(selection.posted_rate).all()
        or selection.posted_rate.le(0).any()
    ):
        raise ValueError("Unexpected invalid labeled target.")
    return selection


def comparison_splits(
    selection: pd.DataFrame, audit: Path = AUDIT, *, extended_stress: bool = False
) -> list[Split]:
    splits = [
        Split(name, train, evaluation)
        for name, train, evaluation in selection_folds(selection)
    ]
    prior, august = splits[-1].train, splits[-1].evaluation
    summary = json.loads(audit.read_text())
    for name, key in (("interior", "city_stress"), ("peripheral", "peripheral_stress")):
        info = summary[key]
        cities = tuple(info["held_cities"])
        train = prior.loc[~(prior.pickup.isin(cities) | prior.delivery.isin(cities))]
        held = (august.pickup.isin(cities) | august.delivery.isin(cities)).to_numpy()
        if (
            len(train) != info["train_rows"]
            or held.sum() != info["held_city_eval_rows"]
            or set(cities) & (set(train.pickup) | set(train.delivery))
        ):
            raise ValueError("Stress membership differs from Phase 2.")
        splits.append(Split(name, train, august, held, cities))
    if extended_stress:
        for original in splits[4:6]:
            for temporal in splits[:3]:
                cities = original.cities
                training = temporal.train
                evaluation = temporal.evaluation
                retained = training.loc[
                    ~(training.pickup.isin(cities) | training.delivery.isin(cities))
                ]
                held = (
                    evaluation.pickup.isin(cities) | evaluation.delivery.isin(cities)
                ).to_numpy()
                assert not set(cities) & (set(retained.pickup) | set(retained.delivery))
                splits.append(
                    Split(
                        f"{original.name}_{temporal.name}",
                        retained,
                        evaluation,
                        held,
                        cities,
                    )
                )
    for split in splits:
        assert split.train.date.max() < split.evaluation.date.min()
        assert set(split.train.load_id).isdisjoint(split.evaluation.load_id)
        assert split.evaluation.date.max() < SELECTION_END
    return splits


def split_manifest(splits):
    def id_hash(frame):
        return hashlib.sha256("\n".join(sorted(frame.load_id)).encode()).hexdigest()

    return {
        split.name: {
            "train_rows": len(split.train),
            "evaluation_rows": len(split.evaluation),
            "train_max": str(split.train.date.max().date()),
            "evaluation_min": str(split.evaluation.date.min().date()),
            "evaluation_max": str(split.evaluation.date.max().date()),
            "train_id_sha256": id_hash(split.train),
            "evaluation_id_sha256": id_hash(split.evaluation),
            "held_cities": list(split.cities),
            "held_rows": int(split.held.sum()) if split.held is not None else None,
        }
        for split in splits
    }


def score_rows(actual, predicted, distance, raw=None):
    rpm = np.asarray(actual) / np.asarray(distance)
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    result = error_metrics(actual, predicted)
    typical = (rpm >= 0.5) & (rpm <= 5)
    high, low = rpm > 5, rpm < 0.5
    errors = predicted - actual
    squared = errors**2
    absolute = np.abs(errors)
    result.update(
        {
            "typical_rows": int(typical.sum()),
            "typical_mae": absolute[typical].mean() if typical.any() else None,
            "typical_rmse": np.sqrt(squared[typical].mean()) if typical.any() else None,
            "high_rows": int(high.sum()),
            "low_rows": int(low.sum()),
            "high_mae": absolute[high].mean() if high.any() else None,
            "low_mae": absolute[low].mean() if low.any() else None,
            "high_sse_share_pct": 100 * squared[high].sum() / squared.sum()
            if squared.sum()
            else 0,
            "low_sse_share_pct": 100 * squared[low].sum() / squared.sum()
            if squared.sum()
            else 0,
            "floored_predictions": int((np.asarray(raw) < 1).sum())
            if raw is not None
            else None,
        }
    )
    return result


def evaluate_predictions(model_name, splits, predictions, raw=None):
    """Calculate pooled outer metrics and both held/seen stress subsets."""
    rows = []
    pooled_actual, pooled_pred, pooled_dist, pooled_raw = [], [], [], []
    for split in splits:
        prediction = predictions[split.name]
        unguarded = None if raw is None else raw[split.name]
        actual = split.evaluation.posted_rate.to_numpy()
        distance = split.evaluation.distance.to_numpy()
        masks = (("all", np.ones(len(actual), dtype=bool)),)
        if split.held is not None:
            masks += (("held", split.held), ("seen", ~split.held))
        for subset, mask in masks:
            rows.append(
                {
                    "model": model_name,
                    "split": split.name,
                    "subset": subset,
                    **score_rows(
                        actual[mask],
                        prediction[mask],
                        distance[mask],
                        None if unguarded is None else unguarded[mask],
                    ),
                }
            )
        if split.held is None:
            pooled_actual.extend(actual)
            pooled_pred.extend(prediction)
            pooled_dist.extend(distance)
            if unguarded is not None:
                pooled_raw.extend(unguarded)
    rows.append(
        {
            "model": model_name,
            "split": "pooled",
            "subset": "all",
            **score_rows(
                pooled_actual,
                pooled_pred,
                pooled_dist,
                pooled_raw if raw is not None else None,
            ),
        }
    )
    return rows


def run_models(
    selection: pd.DataFrame,
    specs: list[ModelSpec],
    directory: Path,
    *,
    extended_stress: bool = False,
):
    directory.mkdir(parents=True, exist_ok=True)
    splits = comparison_splits(selection, extended_stress=extended_stress)
    keys = pd.concat(
        [
            pd.DataFrame(
                {"split": split.name, "load_id": split.evaluation.load_id.to_numpy()}
            )
            for split in splits
        ],
        ignore_index=True,
    )
    metrics, fits, runtimes, failures = [], [], [], []
    configurations = {
        "models": [asdict(spec) for spec in specs],
        "early_stopping": {
            "max_iterations": MAX_ITERATIONS,
            "patience": PATIENCE,
            "inner_period": "last calendar month of each outer training set",
            "rpm_metric": "distance-weighted target MAE; proportional to dollar MAE",
            "log_metric": "log-target MAE; outer metrics always dollars",
            "refit": "entire outer training set at best iteration",
        },
        "split_membership": split_manifest(splits),
    }
    (directory / "configuration.json").write_text(
        json.dumps(configurations, indent=2) + "\n"
    )

    for spec in specs:
        predictions, raw, fit_log, time_log = {}, {}, [], []
        for split in splits:
            started = perf_counter()
            try:
                fitted = fit_model(
                    split.train, spec, allow_diagnostic=spec.diagnostic_quote
                )
                unguarded = fitted.predict_raw(
                    split.evaluation, diagnostic=spec.diagnostic_quote
                )
                if not np.isfinite(unguarded).all():
                    raise ValueError("Nonfinite predictions.")
                raw[split.name] = unguarded
                predictions[split.name] = np.maximum(unguarded, 1)
                fit_log.append(
                    {
                        "model": spec.name,
                        "split": split.name,
                        "train_rows": len(split.train),
                        "iterations": fitted.iterations,
                        "inner_train_rows": fitted.inner_train_rows,
                        "inner_eval_rows": fitted.inner_eval_rows,
                        "inner_eval_start": fitted.inner_eval_start,
                        "correction_rows": fitted.correction_rows,
                        "inner_correction_rows": fitted.inner_correction_rows,
                    }
                )
                time_log.append(
                    {
                        "model": spec.name,
                        "split": split.name,
                        "seconds": perf_counter() - started,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - isolate and log failed experiment configurations
                failures.append(
                    {
                        "model": spec.name,
                        "split": split.name,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )
                print(
                    f"FAILED {spec.name} {split.name}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                break
        if len(predictions) == len(splits):
            rows = evaluate_predictions(spec.name, splits, predictions, raw)
            metrics.extend(rows)
            fits.extend(fit_log)
            runtimes.extend(time_log)
            keys[spec.name] = np.concatenate(
                [predictions[split.name] for split in splits]
            )
            pooled = next(row for row in rows if row["split"] == "pooled")
            stress = [row["mae"] for row in rows if row["subset"] == "held"]
            print(
                f"{spec.name:38s} MAE {pooled['mae']:7.2f} typical {pooled['typical_mae']:6.2f} "
                f"stress {stress[0]:7.2f}/{stress[1]:7.2f} "
                f"({sum(row['seconds'] for row in time_log):.1f}s)",
                flush=True,
            )
        # Preserve completed work and actual failures even if a later fit is interrupted.
        pd.DataFrame(metrics).to_csv(directory / "metrics.csv", index=False)
        pd.DataFrame(fits).to_csv(directory / "fit_details.csv", index=False)
        pd.DataFrame(runtimes).to_csv(directory / "runtimes.csv", index=False)
        keys.to_csv(directory / "private_oof.csv", index=False)
        (directory / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    if failures:
        raise RuntimeError(
            f"{len(failures)} model configurations failed; see {directory / 'failures.json'}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Run named configurations; default is core matrix.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Replay the full registered selection matrix.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / ".cache" / "phase3" / "core"
    )
    parser.add_argument(
        "--extended-stress",
        action="store_true",
        help="Repeat both withheld-city masks in May–July.",
    )
    args = parser.parse_args()
    if args.all_models and args.models:
        parser.error("Choose --all-models or --models, not both.")
    specs = (
        list(REGISTRY.values())
        if args.all_models
        else (CORE if args.models is None else [REGISTRY[name] for name in args.models])
    )
    selection = read_selection(ROOT / "train-test.csv")
    # OOF predictions stay in ignored cache; only aggregate evidence is committed.
    cache = ROOT / ".cache"
    if not args.output_dir.resolve().is_relative_to(cache.resolve()):
        raise ValueError(
            "Run output (including private OOF predictions) must be inside the local cache."
        )
    run_models(selection, specs, args.output_dir, extended_stress=args.extended_stress)


if __name__ == "__main__":
    main()
