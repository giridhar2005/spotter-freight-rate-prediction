"""Development-only residual pattern analysis and inference contract checks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError
from sklearn.tree import DecisionTreeRegressor, plot_tree

from src.audit_data import city_coordinates
from src.features import FreightFeatures

ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROWS_THROUGH_AUGUST = 38_477
OUT = ROOT / "results/phase45"
TREE_FEATURES = [
    "distance_miles",
    "flatbed",
    "reefer",
    "weight_lb_abs_imputed",
    "weight_missing",
    "weight_negative",
    "market_index_daily",
    "market_index_prior7",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "mean_lat",
    "midpoint_longitude",
    "weekday",
    "month_index",
]
PIPELINE_FEATURES = [
    "flatbed",
    "reefer",
    "weight_missing",
    "weight_negative",
    "weight_10klb",
    "market_daily",
    "market_prior7",
    "mean_lat",
    "mean_lon",
    "weekday",
    "time_months",
]


def load_oof_residuals() -> tuple[pd.DataFrame, dict[str, int]]:
    """Join saved May-Aug OOF predictions to the chronologically earlier labels."""
    labels = pd.read_csv(ROOT / "train-test.csv", nrows=TRAIN_ROWS_THROUGH_AUGUST)
    labels["date"] = pd.to_datetime(labels.date)
    if labels.date.max() >= pd.Timestamp("2025-09-01"):
        raise ValueError("Residual discovery must use January-August labels only.")
    expected = {"2025-05": 4913, "2025-06": 4783, "2025-07": 4912, "2025-08": 4759}
    required = {
        "split",
        "load_id",
        "economic_ols_market_lag_spatial",
        "economic_huber_market_recent",
    }
    candidates = sorted((ROOT / ".cache/phase3").glob("**/private_oof.csv"))
    oof = None
    for candidate in candidates:
        header = set(pd.read_csv(candidate, nrows=0).columns)
        if not required.issubset(header):
            continue
        values = pd.read_csv(candidate, usecols=sorted(required))
        values = values[values.split.isin(expected)].copy()
        if (
            values.split.value_counts().to_dict() == expected
            and not values.load_id.duplicated().any()
        ):
            oof = values
            break
    if oof is None:
        raise FileNotFoundError(
            "Phase 3 private OOF predictions are required; replay the frozen development folds first."
        )
    oof = oof[oof.split.isin([f"2025-{month:02d}" for month in range(5, 9)])].copy()
    if oof.load_id.duplicated().any():
        raise ValueError("OOF temporal predictions contain duplicate load IDs.")
    data = oof.merge(labels, on="load_id", validate="one_to_one")
    counts = data.split.value_counts().to_dict()
    if counts != expected or len(data) != 19_367:
        raise ValueError(f"Unexpected OOF fold coverage: {counts}")
    data["frozen_oof_prediction"] = data[
        ["economic_ols_market_lag_spatial", "economic_huber_market_recent"]
    ].mean(axis=1)
    data["residual_actual_minus_prediction"] = (
        data.posted_rate - data.frozen_oof_prediction
    )
    designs = []
    for split, evaluation in data.groupby("split", sort=True):
        month = int(split[-2:])
        training = labels[labels.date < pd.Timestamp(2025, month, 1)]
        pipe = FreightFeatures(use_market=True, market_lag=True, geo_curve=True).fit(
            training
        )
        design = pipe.transform(evaluation)
        design["load_id"] = evaluation.load_id.to_numpy()
        designs.append(design)
    features = pd.concat(designs, ignore_index=True).set_index("load_id")
    derived = [name for name in PIPELINE_FEATURES if name not in data.columns]
    data = data.join(features[derived], on="load_id", validate="one_to_one")
    data["distance_miles"] = data.distance
    data["weight_lb_abs_imputed"] = data.weight_10klb * 10000 + 32000
    data["market_index_daily"] = data.market_daily + 1
    data["market_index_prior7"] = data.market_prior7 + 1
    data["midpoint_longitude"] = data.mean_lon * 10 - 95
    data["month_index"] = data.time_months
    if data[TREE_FEATURES].isna().any().any():
        raise ValueError("OOF discovery design contains missing predictors.")
    return data, counts


def fit_pattern_tree(rows: pd.DataFrame) -> DecisionTreeRegressor:
    """Small descriptive tree; it is not used as an evaluated correction."""
    tree = DecisionTreeRegressor(
        max_depth=3,
        min_samples_leaf=300,
        min_samples_split=600,
        random_state=42,
    )
    tree.fit(rows[TREE_FEATURES], rows.residual_actual_minus_prediction)
    return tree


def geographic_support(training: pd.DataFrame, inference: pd.DataFrame) -> dict:
    """Report coordinate support without target access or model prediction."""
    known = city_coordinates(training).dropna().drop_duplicates("city")
    known_names = set(known.city)
    endpoint_names = pd.concat(
        [inference.pickup.rename("city"), inference.delivery.rename("city")],
        ignore_index=True,
    )
    unseen = sorted(set(endpoint_names.dropna().astype(str)) - known_names)
    loads_with_unseen = inference.pickup.isin(unseen) | inference.delivery.isin(unseen)
    points = [
        inference[["pickup_lat", "pickup_lon"]].to_numpy(dtype=float),
        inference[["delivery_lat", "delivery_lon"]].to_numpy(dtype=float),
    ]
    try:
        hull = Delaunay(known[["lat", "lon"]].to_numpy())
        outside = np.concatenate([hull.find_simplex(part) < 0 for part in points])
    except QhullError:
        outside = np.zeros(sum(len(part) for part in points), dtype=bool)
    return {
        "inference_rows": len(inference),
        "unseen_cities": unseen,
        "unseen_city_count": len(unseen),
        "loads_involving_unseen_city": int(loads_with_unseen.sum()),
        "outside_training_coordinate_hull_endpoints": int(outside.sum()),
        "endpoint_count": len(outside),
        "policy": "allow supplied valid coordinates; flag unseen/out-of-hull locations for monitoring",
    }


def run_analysis() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    data, fold_counts = load_oof_residuals()
    model = fit_pattern_tree(data)
    feature_names = np.asarray(TREE_FEATURES)
    structure = []
    appearances: dict[str, int] = {name: 0 for name in TREE_FEATURES}
    for split, rows in data.groupby("split", sort=True):
        tree = fit_pattern_tree(rows)
        t = tree.tree_
        used = sorted({TREE_FEATURES[i] for i in t.feature if i >= 0})
        for feature in used:
            appearances[feature] += 1
        structure.append(
            {
                "fold": split,
                "n": len(rows),
                "split_features": ";".join(used),
                "tree_depth": int(tree.get_depth()),
                "leaves": int(tree.get_n_leaves()),
            }
        )
    pd.DataFrame(structure).to_csv(OUT / "residual_tree_stability.csv", index=False)

    tree = model.tree_
    leaves = model.apply(data[TREE_FEATURES])
    leaf_rows = []
    for leaf in np.unique(leaves):
        subset = data.loc[leaves == leaf]
        leaf_rows.append(
            {
                "leaf": int(leaf),
                "rows": len(subset),
                "mean_residual_actual_minus_prediction": subset.residual_actual_minus_prediction.mean(),
                "median_residual_actual_minus_prediction": subset.residual_actual_minus_prediction.median(),
                "mae_before_correction": subset.residual_actual_minus_prediction.abs().mean(),
                "folds_present": int(subset.split.nunique()),
            }
        )
    pd.DataFrame(leaf_rows).to_csv(OUT / "residual_tree_leaves.csv", index=False)
    pd.DataFrame(
        [
            {"feature": key, "folds_with_split": value}
            for key, value in appearances.items()
        ]
    ).sort_values(["folds_with_split", "feature"], ascending=[False, True]).to_csv(
        OUT / "residual_tree_feature_stability.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(15, 7.5))
    plot_tree(
        model,
        feature_names=feature_names,
        filled=True,
        rounded=False,
        impurity=False,
        proportion=True,
        precision=2,
        ax=ax,
        node_ids=False,
        fontsize=9,
    )
    ax.set_title(
        "Where the frozen economic blend misses\nMay–August out-of-fold residual patterns",
        loc="left",
        fontsize=16,
        fontweight="bold",
        pad=15,
    )
    fig.text(
        0.01,
        0.01,
        "Leaf values are mean actual − prediction ($); node support is share of OOF loads. Descriptive only.",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "oof_residual_tree.png", dpi=180, facecolor="white")
    plt.close(fig)
    summary = {
        "rows": len(data),
        "fold_counts": fold_counts,
        "labels_through": str(data.date.max().date()),
        "features": TREE_FEATURES,
        "tree": {
            "max_depth": 3,
            "min_samples_leaf": 300,
            "min_samples_split": 600,
            "seed": 42,
            "leaves": int(model.get_n_leaves()),
            "depth": int(model.get_depth()),
        },
        "note": "Residual structure is diagnostic, fitted to OOF May-Aug observations; no residual correction, holdout data, or model reselection.",
    }
    geo_train = pd.read_csv(
        ROOT / "train-test.csv",
        nrows=TRAIN_ROWS_THROUGH_AUGUST,
        usecols=[
            "pickup",
            "delivery",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        ],
    )
    geo_inference = pd.read_csv(
        ROOT / "validation.csv",
        usecols=[
            "load_id",
            "pickup",
            "delivery",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        ],
    )
    geo = geographic_support(geo_train, geo_inference)
    summary["feature_only_final_geographic_support"] = geo
    (OUT / "geographic_support.json").write_text(json.dumps(geo, indent=2) + "\n")
    (OUT / "residual_tree_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def verify_explicit_context_invariance(
    model, batch: pd.DataFrame, context: pd.DataFrame
) -> dict:
    """Compare whole, reordered and chunked inference under one immutable context."""
    full = model.predict(batch, market_context=context)
    reversed_batch = batch.iloc[::-1]
    reordered = model.predict(reversed_batch, market_context=context)[::-1]
    chunked = np.concatenate(
        [
            model.predict(batch.iloc[start : start + 257], market_context=context)
            for start in range(0, len(batch), 257)
        ]
    )
    max_difference = float(
        max(np.max(np.abs(full - reordered)), np.max(np.abs(full - chunked)))
    )
    if max_difference > 1e-8 or not np.isfinite(full).all():
        raise AssertionError(
            f"Explicit-context inference is not invariant: {max_difference}"
        )
    return {
        "rows": len(batch),
        "chunks": int(np.ceil(len(batch) / 257)),
        "max_abs_difference": max_difference,
        "finite_positive": bool(np.isfinite(full).all() and (full > 0).all()),
    }


def inference_preflight(
    model, batch: pd.DataFrame, market_context: pd.DataFrame, expected_ids: pd.Series
) -> tuple[np.ndarray, dict]:
    """Validate the complete request once, then permit invariant chunked scoring."""
    if (
        "load_id" not in batch
        or batch.load_id.isna().any()
        or batch.load_id.duplicated().any()
    ):
        raise ValueError("Inference batch must have unique, nonmissing load_id values.")
    expected = pd.Series(expected_ids)
    if (
        expected.isna().any()
        or expected.duplicated().any()
        or set(batch.load_id) != set(expected)
    ):
        raise ValueError("Inference batch is incomplete or differs from expected IDs.")
    if not {"date", "market_index"}.issubset(market_context.columns):
        raise ValueError("Explicit observed market context is required.")
    dates = pd.to_datetime(market_context.date, errors="coerce").dt.normalize()
    values = pd.to_numeric(market_context.market_index, errors="coerce")
    usable = dates.notna() & values.notna() & np.isfinite(values)
    requested = set(pd.to_datetime(batch.date).dt.normalize())
    if not requested.issubset(set(dates[usable])):
        raise ValueError("Market context lacks an observed value for a requested date.")
    if "load_id" in market_context and market_context.load_id.duplicated().any():
        raise ValueError("Market context contains duplicate load IDs.")

    # Exercise the fitted preprocessing and coordinate guards before partitioning.
    for component in model.components:
        component.design(batch, market_context=market_context)
    predictions = model.predict(batch, market_context=market_context)

    known = set(model.components[0].features.coordinates.index)
    endpoint_names = pd.concat([batch.pickup, batch.delivery]).dropna().astype(str)
    unseen = sorted(set(endpoint_names) - known)
    points = np.vstack(
        [
            batch[["pickup_lat", "pickup_lon"]].to_numpy(dtype=float),
            batch[["delivery_lat", "delivery_lon"]].to_numpy(dtype=float),
        ]
    )
    reference = (
        model.components[0]
        .features.coordinates[["lat", "lon"]]
        .drop_duplicates()
        .to_numpy()
    )
    try:
        outside = Delaunay(reference).find_simplex(points) < 0
    except QhullError:
        outside = np.zeros(len(points), dtype=bool)
    report = {
        "rows": len(batch),
        "expected_ids_match": True,
        "market_dates_covered": len(requested),
        "market_context_rows": len(market_context),
        "unseen_city_count": len(unseen),
        "unseen_cities": unseen,
        "endpoint_coordinates_outside_training_hull": int(outside.sum()),
        "endpoint_coordinate_count": len(points),
        "geography_action": "flag for review; continuous-coordinate prediction allowed",
        "prediction_valid": bool(
            np.isfinite(predictions).all() and (predictions > 0).all()
        ),
    }
    return predictions, report


if __name__ == "__main__":
    print(json.dumps(run_analysis(), indent=2))
