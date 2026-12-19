"""Fold-fitted feature construction shared by statistical and production models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit_data import city_coordinates

COST = ["distance_kmi", "flatbed", "reefer", "distance_flatbed", "distance_reefer"]
WEIGHT = ["weight_10klb", "distance_weight", "weight_missing", "weight_negative"]
CALENDAR = [f"distance_weekday_{day}" for day in range(1, 7)]
MARKET = ["market_daily", "distance_market", "market_flatbed", "market_reefer"]
GEO = [
    name
    for side in ("pickup", "delivery")
    for axis in ("lat", "lon")
    for name in (f"{side}_{axis}", f"distance_{side}_{axis}")
]
ROW_MARKET = ["distance_market_deviation"]
CURVE = ["sqrt_distance", "sqrt_distance_flatbed", "sqrt_distance_reefer"]
TREND = ["distance_time_months"]
SYMMETRIC_GEO = ["mean_lat", "mean_lon", "distance_mean_lat", "distance_mean_lon"]
MARKET_LAG = ["market_prior7", "distance_market_prior7"]
GEO_CURVE = ["distance_mean_lat_sq", "distance_mean_lon_sq", "distance_mean_lat_lon"]


def economic_columns(
    use_market: bool, market_lag: bool = False, geo_curve: bool = False
) -> list[str]:
    """Exact Phase 2 curved dollar-price formulation."""
    return (
        COST
        + WEIGHT
        + CALENDAR
        + (MARKET if use_market else [])
        + GEO
        + CURVE
        + (MARKET_LAG if market_lag else [])
        + (GEO_CURVE if geo_curve else [])
    )


def tree_columns(
    use_market: bool,
    use_time: bool,
    compact: bool = False,
    market_lag: bool = False,
    geo_curve: bool = False,
) -> list[str]:
    if compact:
        # Once the economic stage explains scale, test a smaller correction
        # design that does not duplicate every engineered interaction.
        columns = [
            "distance_kmi",
            "flatbed",
            "reefer",
            "weight_10klb",
            "weight_missing",
            "weight_negative",
            "weekday",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "mean_lat",
            "mean_lon",
        ]
        return (
            columns
            + (["market_daily"] if use_market else [])
            + (["time_months"] if use_time else [])
            + (MARKET_LAG if market_lag else [])
            + (GEO_CURVE if geo_curve else [])
        )
    # Retain the economics-informed interactions and expose known calendar
    # date and continuous geography to both boosting implementations.
    return (
        economic_columns(use_market, market_lag, geo_curve)
        + SYMMETRIC_GEO
        + ["weekday"]
        + (["time_months"] if use_time else [])
    )


class FreightFeatures:
    """Learn imputation and city lookup from fit rows only.

    Market-enabled models assume a same-day, unlabeled batch is already
    observed. Date medians use that date's features alone. For a chart with
    no market column the caller must supply an explicit same-day context.
    """

    def __init__(
        self, use_market: bool, market_lag: bool = False, geo_curve: bool = False
    ):
        self.use_market = use_market
        self.market_lag = market_lag
        self.geo_curve = geo_curve
        if market_lag and not use_market:
            raise ValueError("Lagged market requires an available market context.")

    def fit(self, frame: pd.DataFrame) -> FreightFeatures:
        self.weight_medians = frame.weight.abs().groupby(frame.equipment).median()
        self.fallback_weight = float(frame.weight.abs().median())
        if not np.isfinite(self.fallback_weight):
            raise ValueError("Training needs at least one observed weight.")
        if self.use_market:
            self.fallback_market = float(frame.market_index.median())
            if not np.isfinite(self.fallback_market):
                raise ValueError("Market model requires observed training market data.")
            if self.market_lag:
                dates = pd.to_datetime(frame.date).dt.normalize()
                self.market_history = frame.groupby(dates).market_index.median()
        self.coordinates = pd.DataFrame(columns=["lat", "lon"])
        city_fields = {
            "pickup",
            "delivery",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        }
        if city_fields.issubset(frame.columns):
            coordinates = city_coordinates(frame).dropna()
            if coordinates.city.duplicated().any():
                raise ValueError("Training coordinates are inconsistent for a city.")
            self.coordinates = coordinates.set_index("city")[["lat", "lon"]]
        return self

    def transform(
        self, frame: pd.DataFrame, *, market_context: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        required = {"date", "distance", "equipment"}
        if missing := required.difference(frame.columns):
            raise ValueError(f"Missing required load fields: {sorted(missing)}")
        if frame.empty:
            raise ValueError("Prediction batch must contain at least one load.")
        if not frame.equipment.isin(["Dry Van", "Flatbed", "Reefer"]).all():
            raise ValueError("Unsupported or missing equipment category.")
        dates = pd.to_datetime(frame.date).dt.normalize()
        distance = pd.to_numeric(frame.distance, errors="raise") / 1000
        if (
            dates.isna().any()
            or not np.isfinite(distance).all()
            or distance.le(0).any()
        ):
            raise ValueError("Valid dates and positive distances are required.")
        flatbed = frame.equipment.eq("Flatbed").astype(float)
        reefer = frame.equipment.eq("Reefer").astype(float)
        raw_weight = (
            pd.to_numeric(frame.weight, errors="raise")
            if "weight" in frame
            else pd.Series(np.nan, index=frame.index, dtype=float)
        )
        weight = (
            raw_weight.abs()
            .fillna(frame.equipment.map(self.weight_medians))
            .fillna(self.fallback_weight)
        )
        weight = (weight - 32000) / 10000
        features = pd.DataFrame(
            {
                "distance_kmi": distance,
                "flatbed": flatbed,
                "reefer": reefer,
                "distance_flatbed": distance * flatbed,
                "distance_reefer": distance * reefer,
                "weight_10klb": weight,
                "distance_weight": distance * weight,
                "weight_missing": raw_weight.isna().astype(float),
                "weight_negative": raw_weight.lt(0).astype(float),
                "sqrt_distance": np.sqrt(distance),
                "sqrt_distance_flatbed": np.sqrt(distance) * flatbed,
                "sqrt_distance_reefer": np.sqrt(distance) * reefer,
                "distance_time_months": distance
                * (dates - pd.Timestamp("2025-01-01")).dt.days
                / 30.4375,
                "time_months": (dates - pd.Timestamp("2025-01-01")).dt.days / 30.4375,
                "weekday": dates.dt.weekday,
            },
            index=frame.index,
        )
        if self.use_market:
            if market_context is None:
                if "market_index" not in frame:
                    raise ValueError(
                        "Supply observed same-day market context for a market model."
                    )
                medians = frame.groupby(dates).market_index.median()
                daily = dates.map(medians)
            else:
                if not {"date", "market_index"}.issubset(market_context.columns):
                    raise ValueError("Market context requires date and market_index.")
                context_dates = pd.to_datetime(market_context.date).dt.normalize()
                if context_dates.isna().any():
                    raise ValueError("Market context dates must be valid.")
                medians = market_context.groupby(context_dates).market_index.median()
                if not dates.isin(medians.index).all():
                    raise ValueError(
                        "Same-day market context is missing requested dates."
                    )
                # A fixed chart is only valid with observed context for all its dates.
                if "market_index" not in frame and dates.map(medians).isna().any():
                    raise ValueError(
                        "Chart market context must include an observed value each date."
                    )
                daily = dates.map(medians)
            daily = daily.fillna(self.fallback_market)
            market = daily - 1
            features["market_daily"] = market
            features["distance_market"] = distance * market
            features["market_flatbed"] = distance * market * flatbed
            features["market_reefer"] = distance * market * reefer
            if self.market_lag:
                # Only prior calendar days contribute. Known training history
                # bridges the fold boundary; earlier context dates bridge chart batches.
                history = pd.concat([self.market_history, medians]).sort_index(
                    kind="stable"
                )
                history = history[~history.index.duplicated(keep="last")]
                calendar = history.reindex(
                    pd.date_range(history.index.min(), history.index.max())
                )
                prior = calendar.shift(1).rolling(7, min_periods=1).mean()
                prior_market = dates.map(prior).fillna(daily) - 1
                features["market_prior7"] = prior_market
                features["distance_market_prior7"] = distance * prior_market
            # Retained for the Phase 2 diagnostic, never selected in production.
            individual = (
                frame.market_index.fillna(daily) if "market_index" in frame else daily
            )
            features["distance_market_deviation"] = distance * (individual - daily)
        for day in range(1, 7):
            features[f"distance_weekday_{day}"] = distance * dates.dt.weekday.eq(day)
        for side in ("pickup", "delivery"):
            for axis, center in (("lat", 35), ("lon", -95)):
                name = f"{side}_{axis}"
                values = (
                    pd.to_numeric(frame[name], errors="raise")
                    if name in frame
                    else pd.Series(np.nan, index=frame.index)
                )
                if values.isna().any() and side in frame:
                    values = values.fillna(frame[side].map(self.coordinates[axis]))
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"Missing coordinates for {side}; supply coordinates or a known city."
                    )
                limit = 90 if axis == "lat" else 180
                if not values.between(-limit, limit).all():
                    raise ValueError(f"Invalid geographic coordinate range for {name}.")
                features[name] = (values - center) / 10
                features[f"distance_{name}"] = distance * features[name]
        for axis in ("lat", "lon"):
            features[f"mean_{axis}"] = (
                features[f"pickup_{axis}"] + features[f"delivery_{axis}"]
            ) / 2
            features[f"distance_mean_{axis}"] = distance * features[f"mean_{axis}"]
        if self.geo_curve:
            # Symmetric low-order spatial curvature, keeping supplied mileage.
            for term, first, second in (
                ("lat_sq", "lat", "lat"),
                ("lon_sq", "lon", "lon"),
                ("lat_lon", "lat", "lon"),
            ):
                product = (
                    features[f"pickup_{first}"] * features[f"pickup_{second}"]
                    + features[f"delivery_{first}"] * features[f"delivery_{second}"]
                ) / 2
                features[f"distance_mean_{term}"] = distance * product
        if not np.isfinite(features.to_numpy()).all():
            raise ValueError("Feature matrix contains nonfinite values.")
        return features
