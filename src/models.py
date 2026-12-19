"""Freight regressors with explicit target transforms and training-only stopping."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    COST,
    CURVE,
    WEIGHT,
    FreightFeatures,
    economic_columns,
    tree_columns,
)
from src.phase2_experiments import HUBER_PARAMS, SEED

MAX_ITERATIONS = 700
PATIENCE = 50


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    target: str = "rate"
    use_market: bool = True
    loss: str = "mae"
    use_time: bool = True
    diagnostic_quote: bool = False
    depth: int | None = None
    recency_days: int | None = None
    compact: bool = False
    base_recency_days: int | None = None
    forward_residuals: bool = False
    market_lag: bool = False
    geo_curve: bool = False
    physical_base: bool = False

    def __post_init__(self):
        if self.family not in ("median", "ols", "huber", "catboost", "lightgbm"):
            raise ValueError(f"Unknown family: {self.family}")
        if self.target not in (
            "rate",
            "rpm",
            "log",
            "residual",
            "residual_rpm",
            "log_residual",
        ):
            raise ValueError(f"Unknown target: {self.target}")
        if self.loss not in ("mae", "rmse"):
            raise ValueError(f"Unknown loss: {self.loss}")
        if self.market_lag and not self.use_market:
            raise ValueError("Lagged market requires an available market context.")
        if self.forward_residuals and not self.is_hybrid:
            raise ValueError("Forward residuals require an economic residual model.")
        if self.diagnostic_quote and not self.is_tree:
            raise ValueError("Quote ablation is restricted to trees.")
        if any(
            days is not None and days <= 0
            for days in (self.recency_days, self.base_recency_days)
        ):
            raise ValueError("Recency half-life must be positive.")

    @property
    def is_tree(self) -> bool:
        return self.family in ("catboost", "lightgbm")

    @property
    def is_hybrid(self) -> bool:
        return self.target in ("residual", "residual_rpm", "log_residual")


def base_columns(spec: ModelSpec) -> list[str]:
    # The compact physical stage handles mileage, equipment and weight;
    # the residual stage then learns contextual market, calendar and geography.
    if spec.physical_base:
        return COST + WEIGHT + CURVE
    return economic_columns(spec.use_market, spec.market_lag, spec.geo_curve)


def columns_for(spec: ModelSpec) -> list[str]:
    if spec.is_tree:
        columns = tree_columns(
            spec.use_market,
            spec.use_time,
            spec.compact,
            spec.market_lag,
            spec.geo_curve,
        )
        if spec.diagnostic_quote:
            columns = columns + ["diagnostic_quote"]
        return columns
    return base_columns(spec)


def training_target(frame: pd.DataFrame, target: str, baseline=None) -> np.ndarray:
    rates = frame.posted_rate.to_numpy(dtype=float)
    if target == "log":
        return np.log(rates)
    if target == "log_residual":
        return np.log(rates / np.maximum(np.asarray(baseline), 1.0))
    if target in ("residual", "residual_rpm"):
        rates = rates - np.asarray(baseline)
    if target in ("rpm", "residual_rpm"):
        rates = rates / frame.distance.to_numpy(dtype=float)
    return rates


def dollar_prediction(values, distance, target: str, baseline=None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if target == "log_residual":
        return np.maximum(np.asarray(baseline), 1.0) * np.exp(values)
    if target == "log":
        values = np.exp(values)
    if target in ("rpm", "residual_rpm"):
        values = values * np.asarray(distance)
    if target in ("residual", "residual_rpm"):
        values = values + np.asarray(baseline)
    return values


def inner_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stop on the latest complete calendar month of the outer training set."""
    start = train.date.max().to_period("M").start_time
    inner_train = train.loc[train.date < start]
    inner_eval = train.loc[train.date >= start]
    if inner_train.empty or inner_eval.empty:
        raise ValueError("Early stopping requires at least two training months.")
    assert inner_train.date.max() < inner_eval.date.min()
    return inner_train, inner_eval


def _linear(robust: bool):
    return make_pipeline(
        StandardScaler(),
        HuberRegressor(**HUBER_PARAMS) if robust else LinearRegression(),
    )


def _fit_linear(x, y, robust, weights=None):
    estimator = _linear(robust)
    if weights is None:
        return estimator.fit(x, y)
    name = "huberregressor" if robust else "linearregression"
    return estimator.fit(x, y, **{f"{name}__sample_weight": weights})


@dataclass
class FittedFreightModel:
    spec: ModelSpec
    features: FreightFeatures
    estimator: Any = None
    baseline: Any = None
    iterations: int | None = None
    inner_train_rows: int | None = None
    inner_eval_rows: int | None = None
    inner_eval_start: str | None = None
    correction_rows: int | None = None
    inner_correction_rows: int | None = None

    def design(self, frame, market_context=None, *, diagnostic=False):
        x = self.features.transform(frame, market_context=market_context)
        if self.spec.diagnostic_quote:
            if not diagnostic:
                raise ValueError(
                    "Quote configurations are restricted to diagnostic evaluation."
                )
            x["diagnostic_quote"] = frame.quote_signal
        return x

    def baseline_prediction(self, x):
        if self.baseline is None:
            return None
        return self.baseline.predict(x[base_columns(self.spec)])

    def predict_raw(
        self, frame, *, market_context=None, diagnostic=False
    ) -> np.ndarray:
        if self.spec.family == "median":
            fallback, medians = self.estimator
            return (
                frame.distance * frame.equipment.map(medians).fillna(fallback)
            ).to_numpy()
        x = self.design(frame, market_context, diagnostic=diagnostic)
        values = self.estimator.predict(x[columns_for(self.spec)])
        raw = dollar_prediction(
            values, frame.distance, self.spec.target, self.baseline_prediction(x)
        )
        if not np.isfinite(raw).all():
            raise ValueError("Model generated nonfinite dollar predictions.")
        return raw

    def predict(self, frame, *, market_context=None) -> np.ndarray:
        """Apply the positive-dollar output contract to predictions only."""
        return np.maximum(self.predict_raw(frame, market_context=market_context), 1.0)


def forward_baseline_predictions(train: pd.DataFrame, spec: ModelSpec) -> pd.Series:
    """Learn correction labels from expanding forecasts within the fit period.

    The first month initializes the economic stage. Each later month receives
    predictions from an OLS fit on strictly earlier labels. The eventual base
    still trains on every outer-training observation.
    """
    dates = train.date.dt.to_period("M")
    predictions = []
    base_spec = ModelSpec(
        "forward_economic",
        "ols",
        use_market=spec.use_market,
        recency_days=spec.base_recency_days,
        market_lag=spec.market_lag,
        geo_curve=spec.geo_curve,
        physical_base=spec.physical_base,
    )
    for month in sorted(dates.unique())[1:]:
        prior = train.loc[dates < month]
        evaluation = train.loc[dates == month]
        model = fit_model(prior, base_spec)
        predictions.append(
            pd.Series(model.predict_raw(evaluation), index=evaluation.index)
        )
    if not predictions:
        raise ValueError("Forward residual correction needs at least two fit months.")
    return pd.concat(predictions)


def _prepare(train, spec, diagnostic):
    fitted = FittedFreightModel(
        spec,
        FreightFeatures(spec.use_market, spec.market_lag, spec.geo_curve).fit(train),
    )
    x = fitted.design(train, diagnostic=diagnostic)
    if spec.is_hybrid:
        fitted.baseline = _fit_linear(
            x[base_columns(spec)],
            train.posted_rate,
            False,
            _weights(train, spec.base_recency_days),
        )
        if spec.forward_residuals:
            forward = forward_baseline_predictions(train, spec)
            correction = train.loc[forward.index]
            fitted.correction_rows = len(correction)
            return (
                fitted,
                x.loc[forward.index, columns_for(spec)],
                training_target(correction, spec.target, forward.to_numpy()),
                correction,
            )
        fitted.correction_rows = len(train)
    y = training_target(train, spec.target, fitted.baseline_prediction(x))
    return fitted, x[columns_for(spec)], y, train


def _weights(frame, half_life):
    if half_life is None:
        return None
    age = (frame.date.max() - frame.date).dt.days.to_numpy()
    weights = np.exp2(-age / half_life)
    return weights / weights.mean()


def _eval_weights(frame, spec):
    # Weighted MAE in RPM space is proportional to unweighted dollar MAE.
    if spec.target in ("rpm", "residual_rpm"):
        distance = frame.distance.to_numpy()
        return distance / distance.mean()
    return None


def _tree(spec, iterations):
    depth = spec.depth or (4 if spec.is_hybrid else 6)
    if spec.family == "catboost":
        return CatBoostRegressor(
            iterations=iterations,
            depth=depth,
            learning_rate=0.05,
            loss_function="MAE" if spec.loss == "mae" else "RMSE",
            eval_metric="MAE",
            l2_leaf_reg=5,
            random_seed=SEED,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
    if spec.family == "lightgbm":
        return lgb.LGBMRegressor(
            n_estimators=iterations,
            max_depth=depth,
            num_leaves=min(31, 2**depth - 1),
            min_child_samples=50 if spec.is_hybrid else 30,
            learning_rate=0.05,
            objective="regression_l1" if spec.loss == "mae" else "regression",
            metric="l1",
            reg_lambda=3,
            random_state=SEED,
            n_jobs=2,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
    raise ValueError(f"Unknown tree library: {spec.family}")


def _stop_iterations(train, spec, diagnostic):
    inner_train, inner_eval = inner_split(train)
    prepared, x_train, y_train, correction_train = _prepare(
        inner_train, spec, diagnostic
    )
    full_eval = prepared.design(inner_eval, diagnostic=diagnostic)
    x_eval = full_eval[columns_for(spec)]
    y_eval = training_target(
        inner_eval, spec.target, prepared.baseline_prediction(full_eval)
    )
    train_weights = _weights(correction_train, spec.recency_days)
    eval_weights = _eval_weights(inner_eval, spec)
    tree = _tree(spec, MAX_ITERATIONS)
    if spec.family == "catboost":
        tree.fit(
            Pool(x_train, y_train, weight=train_weights),
            eval_set=Pool(x_eval, y_eval, weight=eval_weights),
            early_stopping_rounds=PATIENCE,
            use_best_model=True,
        )
        best = tree.get_best_iteration() + 1
    else:
        tree.fit(
            x_train,
            y_train,
            sample_weight=train_weights,
            eval_X=x_eval,
            eval_y=y_eval,
            eval_sample_weight=[eval_weights],
            callbacks=[
                lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        best = tree.best_iteration_
    if not 1 <= best <= MAX_ITERATIONS:
        raise ValueError(f"Invalid early-stopping iteration: {best}")
    return (
        int(best),
        len(inner_train),
        len(inner_eval),
        str(inner_eval.date.min().date()),
        prepared.correction_rows,
    )


def fit_model(
    train: pd.DataFrame,
    spec: ModelSpec,
    *,
    fixed_iterations: int | None = None,
    allow_diagnostic: bool = False,
) -> FittedFreightModel:
    """Choose iterations on an inner temporal split, then fit the entire fold.

    The caller may provide a previously frozen iteration count. Training
    receives labels only from the authorized period.
    """
    if spec.diagnostic_quote and not allow_diagnostic:
        raise ValueError("The production fit path excludes quote_signal.")
    if not np.isfinite(train.posted_rate).all() or train.posted_rate.le(0).any():
        raise ValueError("Training rates must be finite and positive.")
    if spec.family == "median":
        rpm = train.posted_rate / train.distance
        return FittedFreightModel(
            spec,
            FreightFeatures(False).fit(train),
            estimator=(float(rpm.median()), rpm.groupby(train.equipment).median()),
        )
    (
        iterations,
        inner_train_rows,
        inner_eval_rows,
        inner_eval_start,
        inner_correction_rows,
    ) = (
        None,
        None,
        None,
        None,
        None,
    )
    if spec.is_tree:
        if fixed_iterations is None:
            (
                iterations,
                inner_train_rows,
                inner_eval_rows,
                inner_eval_start,
                inner_correction_rows,
            ) = _stop_iterations(train, spec, allow_diagnostic)
        else:
            if not 1 <= fixed_iterations <= MAX_ITERATIONS:
                raise ValueError("Invalid fixed iteration count.")
            iterations = fixed_iterations

    fitted, x, y, correction_train = _prepare(train, spec, allow_diagnostic)
    if spec.is_tree:
        fitted.estimator = _tree(spec, iterations).fit(
            x, y, sample_weight=_weights(correction_train, spec.recency_days)
        )
    else:
        if spec.family not in ("ols", "huber") or spec.target != "rate":
            raise ValueError("Economic references use OLS or Huber in dollars.")
        fitted.estimator = _fit_linear(
            x, y, spec.family == "huber", _weights(train, spec.recency_days)
        )
    fitted.iterations = iterations
    fitted.inner_train_rows = inner_train_rows
    fitted.inner_eval_rows = inner_eval_rows
    fitted.inner_eval_start = inner_eval_start
    fitted.inner_correction_rows = inner_correction_rows
    return fitted


def _validate_load_ids(frame: pd.DataFrame) -> None:
    """Identifiers are input-contract fields and never model features."""
    if "load_id" in frame:
        ids = frame.load_id
        if (
            ids.isna().any()
            or ids.astype(str).str.strip().eq("").any()
            or ids.duplicated().any()
        ):
            raise ValueError(
                "load_id must be unique and nonempty within the input batch."
            )


@dataclass
class FittedCandidate:
    """A frozen, equally weighted economic candidate using the shared pipeline."""

    components: tuple[FittedFreightModel, ...]
    weights: tuple[float, ...]

    def predict(self, frame, *, market_context=None) -> np.ndarray:
        if frame.empty:
            raise ValueError("Prediction batch must contain at least one load.")
        _validate_load_ids(frame)
        if market_context is not None:
            _validate_load_ids(market_context)
            if not market_context.index.is_unique:
                market_context = market_context.reset_index(drop=True)
        if not frame.index.is_unique:
            frame = frame.reset_index(drop=True)
        predictions = [
            component.predict(frame, market_context=market_context)
            for component in self.components
        ]
        return np.average(predictions, axis=0, weights=self.weights)


def fit_frozen_candidate(train: pd.DataFrame, configuration: Path) -> FittedCandidate:
    """Fit only the chosen specification on the caller's authorized training rows."""
    _validate_load_ids(train)
    payload = json.loads(configuration.read_text())
    if payload["strategy"] != "fixed_weight_average":
        raise ValueError("Unknown frozen candidate strategy.")
    specs = tuple(ModelSpec(**component) for component in payload["components"])
    weights = tuple(float(value) for value in payload["weights"])
    if (
        not specs
        or len(specs) != len(weights)
        or not np.isfinite(weights).all()
        or min(weights) <= 0
        or not np.isclose(sum(weights), 1)
        or any(spec.diagnostic_quote for spec in specs)
    ):
        raise ValueError("Invalid frozen production configuration.")
    for spec in specs:
        if payload["columns"][spec.name] != columns_for(spec):
            raise ValueError("Frozen feature columns have changed.")
    return FittedCandidate(tuple(fit_model(train, spec) for spec in specs), weights)
