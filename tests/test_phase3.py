"""Shared feature, target, split and model-lifecycle invariants."""

from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FreightFeatures, economic_columns, tree_columns
from src.models import (
    MAX_ITERATIONS,
    ModelSpec,
    columns_for,
    dollar_prediction,
    fit_frozen_candidate,
    fit_model,
    forward_baseline_predictions,
    inner_split,
    training_target,
)
from src.phase3_experiments import ROOT, comparison_splits, read_selection, score_rows


def fixture():
    """Synthetic chronological loads with two provided city coordinates."""
    rng = np.random.default_rng(42)
    dates = np.repeat(pd.date_range("2025-01-01", "2025-03-31"), 5)
    size = len(dates)
    distance = rng.uniform(100, 1800, size)
    weight = rng.uniform(18000, 44000, size)
    equipment = np.resize(["Dry Van", "Reefer", "Flatbed"], size)
    market = 1 + 0.1 * np.sin(np.arange(size) / 30)
    posted_rate = (
        150
        + distance * (1.7 + 0.2 * (equipment == "Reefer") + 0.2 * market)
        + rng.normal(0, 30, size)
    )
    return pd.DataFrame(
        {
            "load_id": [f"synthetic-{i}" for i in range(size)],
            "date": dates,
            "pickup": "Alpha",
            "delivery": "Beta",
            "pickup_lat": 35.0,
            "pickup_lon": -95.0,
            "delivery_lat": 39.0,
            "delivery_lon": -85.0,
            "distance": distance,
            "weight": weight,
            "equipment": equipment,
            "market_index": market,
            "quote_signal": rng.normal(2, 0.2, size),
            "posted_rate": posted_rate,
        }
    )


class FeatureTests(unittest.TestCase):
    def test_chart_shape_coordinate_lookup_and_market_context(self):
        training = fixture()
        chart = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-12-01", "2025-12-02"]),
                "pickup": ["Alpha", "Alpha"],
                "delivery": ["Beta", "Beta"],
                "distance": [360.0, 360.0],
                "equipment": ["Dry Van", "Dry Van"],
                "weight": [32000.0, 32000.0],
            }
        )
        context = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2025-12-01", "2025-12-01", "2025-12-02", "2025-12-03"]
                ),
                "market_index": [0.9, 1.1, 0.8, 999.0],
            }
        )
        features = FreightFeatures(True).fit(training)
        actual = features.transform(chart, market_context=context)
        enriched = chart.assign(
            pickup_lat=35.0,
            pickup_lon=-95.0,
            delivery_lat=39.0,
            delivery_lon=-85.0,
            market_index=[1.0, 0.8],
        )
        np.testing.assert_allclose(
            actual[economic_columns(True)],
            features.transform(enriched)[economic_columns(True)],
        )
        np.testing.assert_allclose(actual.market_daily, [0.0, -0.2])
        self.assertTrue(set(tree_columns(True, True)).issubset(actual))
        with self.assertRaises(ValueError):
            features.transform(chart)
        with self.assertRaises(ValueError):
            features.transform(chart, market_context=context.iloc[:2])
        with self.assertRaises(ValueError):
            features.transform(chart.assign(pickup="unknown"), market_context=context)

    def test_no_cross_day_or_target_information(self):
        training = fixture()
        eval_frame = training.iloc[:10].copy()
        pipeline = FreightFeatures(True).fit(training.iloc[10:])
        base = pipeline.transform(eval_frame)
        changed = eval_frame.assign(
            posted_rate=999999, quote_signal=-500, load_id="altered"
        )
        pd.testing.assert_frame_equal(base, pipeline.transform(changed))
        second_day = eval_frame.date.max()
        changed.loc[changed.date.eq(second_day), "market_index"] = 1e6
        mask = eval_frame.date.ne(second_day)
        pd.testing.assert_frame_equal(
            base.loc[mask], pipeline.transform(changed).loc[mask]
        )
        free = FreightFeatures(False).fit(training)
        pd.testing.assert_frame_equal(
            free.transform(eval_frame),
            free.transform(changed.drop(columns="market_index")),
        )
        self.assertTrue(
            {"posted_rate", "quote_signal", "load_id", "market_daily"}.isdisjoint(
                free.transform(eval_frame)
            )
        )

    def test_lagged_market_is_strictly_prior_calendar_days(self):
        training = fixture()
        pipeline = FreightFeatures(True, market_lag=True).fit(training)
        chart = training.iloc[:3].assign(
            date=pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-03"]),
            market_index=[1.1, 0.9, 1.2],
        )
        x = pipeline.transform(chart)
        daily = training.groupby("date").market_index.median()
        self.assertAlmostEqual(x.market_prior7.iloc[0], daily.iloc[-7:].mean() - 1)
        mutated = chart.copy()
        mutated.loc[mutated.date.eq(pd.Timestamp("2025-04-03")), "market_index"] = 999.0
        np.testing.assert_allclose(
            x.market_prior7, pipeline.transform(mutated).market_prior7
        )
        mutated.loc[mutated.date.eq(pd.Timestamp("2025-04-01")), "market_index"] = 2.0
        changed = pipeline.transform(mutated)
        self.assertAlmostEqual(changed.market_prior7.iloc[0], x.market_prior7.iloc[0])
        self.assertGreater(changed.market_prior7.iloc[1], x.market_prior7.iloc[1])
        context = chart[["date", "market_index"]]
        from_context = pipeline.transform(
            chart.drop(columns="market_index"), market_context=context
        )
        np.testing.assert_allclose(
            x[economic_columns(True, True)], from_context[economic_columns(True, True)]
        )

    def test_fit_imputation_and_provided_unseen_coordinates(self):
        training = fixture()
        training.loc[training.equipment.eq("Dry Van"), "weight"] = 30000
        pipeline = FreightFeatures(False).fit(training)
        incoming = training.iloc[:1].assign(
            pickup="new city", pickup_lat=42.0, weight=np.nan
        )
        x = pipeline.transform(incoming)
        self.assertAlmostEqual(x.weight_10klb.iloc[0], -0.2)
        self.assertEqual(x.weight_missing.iloc[0], 1)
        self.assertAlmostEqual(x.pickup_lat.iloc[0], 0.7)
        self.assertAlmostEqual(
            pipeline.transform(incoming.assign(weight=-40000)).weight_10klb.iloc[0], 0.8
        )


class ModelTests(unittest.TestCase):
    def test_target_formulations_roundtrip(self):
        data = fixture().iloc[:4]
        baseline = np.array([200.0, 400.0, 600.0, 800.0])
        for target in (
            "rate",
            "rpm",
            "log",
            "residual",
            "residual_rpm",
            "log_residual",
        ):
            transformed = training_target(data, target, baseline)
            back = dollar_prediction(transformed, data.distance, target, baseline)
            np.testing.assert_allclose(back, data.posted_rate)

    def test_selection_and_fixed_stress_membership(self):
        selection = read_selection(ROOT / "train-test.csv")
        self.assertEqual(len(selection), 38477)
        self.assertEqual(selection.date.max(), pd.Timestamp("2025-08-31"))
        splits = comparison_splits(selection)
        self.assertEqual(
            [(len(s.train), len(s.evaluation)) for s in splits[:4]],
            [(19110, 4913), (24023, 4783), (28806, 4912), (33718, 4759)],
        )
        self.assertEqual(
            [(len(s.train), int(s.held.sum())) for s in splits[4:]],
            [(24898, 1226), (26860, 933)],
        )
        for split in splits:
            self.assertLess(split.train.date.max(), split.evaluation.date.min())
            self.assertTrue(
                set(split.train.load_id).isdisjoint(split.evaluation.load_id)
            )
            self.assertTrue(
                set(split.cities).isdisjoint(
                    set(split.train.pickup) | set(split.train.delivery)
                )
            )
            inner_train, inner_eval = inner_split(split.train)
            self.assertLess(inner_train.date.max(), inner_eval.date.min())
            self.assertEqual(len(inner_train) + len(inner_eval), len(split.train))

    def test_hybrid_early_stopping_both_libraries_and_inference(self):
        data = fixture()
        train = data.loc[data.date.dt.month < 3]
        evaluation = data.loc[data.date.dt.month.eq(3)].copy()
        for family in ("catboost", "lightgbm"):
            spec = ModelSpec(family, family, "residual_rpm", True, "mae")
            fitted = fit_model(train, spec)
            self.assertEqual(fitted.inner_eval_start, "2025-02-01")
            self.assertEqual(
                fitted.inner_train_rows + fitted.inner_eval_rows, len(train)
            )
            self.assertTrue(1 <= fitted.iterations <= MAX_ITERATIONS)
            expected = fitted.predict(evaluation)
            self.assertTrue(np.isfinite(expected).all())
            self.assertTrue((expected > 0).all())
            # Labels, load IDs and quote values cannot affect normal predictions.
            np.testing.assert_allclose(
                expected,
                fitted.predict(
                    evaluation.assign(
                        posted_rate=1, quote_signal=-999, load_id="changed"
                    )
                ),
            )
            np.testing.assert_allclose(
                expected, pickle.loads(pickle.dumps(fitted)).predict(evaluation)
            )
            design = fitted.design(evaluation)
            correction = (
                fitted.estimator.predict(design[tree_columns(True, True)])
                * evaluation.distance.to_numpy()
            )
            np.testing.assert_allclose(
                fitted.predict_raw(evaluation),
                fitted.baseline_prediction(design) + correction,
            )

    def test_forward_residuals_use_only_earlier_labels(self):
        data = fixture()
        spec = ModelSpec("forward", "catboost", "residual", forward_residuals=True)
        predicted = forward_baseline_predictions(data, spec)
        changed = data.copy()
        changed.loc[changed.date.dt.month.eq(3), "posted_rate"] *= 10
        np.testing.assert_allclose(
            predicted, forward_baseline_predictions(changed, spec)
        )
        self.assertTrue(data.loc[predicted.index, "date"].dt.month.ge(2).all())
        fitted = fit_model(data, spec, fixed_iterations=2)
        self.assertEqual(fitted.correction_rows, len(predicted))
        # The economic stage is fit on every training row.
        direct = fit_model(data, ModelSpec("ols", "ols"))
        np.testing.assert_allclose(
            fitted.baseline_prediction(fitted.design(data)), direct.predict_raw(data)
        )

    def test_frozen_average_uses_same_complete_batch_and_feature_contract(self):
        train = fixture()
        specs = [
            ModelSpec("main", "ols", market_lag=True, geo_curve=True),
            ModelSpec("complement", "huber", recency_days=45),
        ]
        payload = {
            "strategy": "fixed_weight_average",
            "weights": [0.5, 0.5],
            "components": [asdict(spec) for spec in specs],
            "columns": {spec.name: columns_for(spec) for spec in specs},
        }
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache" / "tmp") as directory:
            path = Path(directory) / "frozen.json"
            path.write_text(json.dumps(payload))
            model = fit_frozen_candidate(train, path)
            chart = pd.DataFrame(
                {
                    "date": pd.to_datetime(["2025-12-01", "2025-12-02"]),
                    "pickup": ["Alpha", "Alpha"],
                    "delivery": ["Beta", "Beta"],
                    "distance": [360.0, 360.0],
                    "weight": [32000.0, 32000.0],
                    "equipment": ["Dry Van", "Dry Van"],
                }
            )
            context = pd.DataFrame(
                {
                    "date": pd.date_range("2025-11-24", "2025-12-02"),
                    "market_index": np.linspace(0.8, 1.1, 9),
                }
            )
            expected = 0.5 * (
                model.components[0].predict(chart, market_context=context)
                + model.components[1].predict(chart, market_context=context)
            )
            np.testing.assert_allclose(
                model.predict(chart, market_context=context), expected
            )
            self.assertTrue((expected > 0).all())
            with self.assertRaises(ValueError):
                model.predict(chart)
            payload["components"][0]["diagnostic_quote"] = True
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                fit_frozen_candidate(train, path)

    def test_saved_phase3_candidate_and_scope_manifest(self):
        directory = ROOT / "results" / "phase3"
        config = json.loads((directory / "frozen_candidate.json").read_text())
        self.assertEqual(config["weights"], [0.5, 0.5])
        self.assertEqual(config["strategy"], "fixed_weight_average")
        for component in config["components"]:
            spec = ModelSpec(**component)
            self.assertFalse(spec.diagnostic_quote)
            self.assertEqual(config["columns"][spec.name], columns_for(spec))
            self.assertTrue(
                {
                    "quote_signal",
                    "diagnostic_quote",
                    "posted_rate",
                    "load_id",
                }.isdisjoint(columns_for(spec))
            )
        reproducibility = json.loads((directory / "reproduction.json").read_text())
        self.assertEqual(reproducibility["standard"]["configurations_checked"], 59)
        self.assertEqual(
            reproducibility["extended_stress"]["configurations_checked"], 7
        )
        self.assertTrue(reproducibility["standard"]["exact_numeric_equality"])
        self.assertTrue(reproducibility["extended_stress"]["exact_numeric_equality"])
        manifest = json.loads((directory / "configuration.json").read_text())[
            "split_membership"
        ]
        for split in manifest.values():
            self.assertLess(split["train_max"], split["evaluation_min"])
            self.assertLess(split["evaluation_max"], "2025-09-01")
        metrics = pd.read_csv(directory / "metrics.csv")
        pooled = metrics.query("split == 'pooled'").set_index("model")
        self.assertEqual(pooled.loc[config["name"], "rows"], 19367)
        self.assertAlmostEqual(
            pooled.loc[config["name"], "mae"], config["selection"]["pooled_mae"]
        )
        self.assertAlmostEqual(
            pooled.loc[config["name"], "typical_mae"],
            config["selection"]["typical_mae"],
        )

    def test_quote_is_diagnostic_only(self):
        training = fixture()
        spec = ModelSpec("quote_test", "catboost", "rpm", diagnostic_quote=True)
        with self.assertRaises(ValueError):
            fit_model(training, spec, fixed_iterations=2)
        fitted = fit_model(training, spec, fixed_iterations=2, allow_diagnostic=True)
        with self.assertRaises(ValueError):
            fitted.predict(training)
        self.assertTrue(
            np.isfinite(fitted.predict_raw(training, diagnostic=True)).all()
        )

    def test_typical_and_tail_metrics_use_unmodified_targets(self):
        metrics = score_rows(
            np.array([200.0, 1000.0, 30.0]),
            np.array([180.0, 200.0, 200.0]),
            [100.0, 100.0, 100.0],
        )
        self.assertEqual(metrics["typical_mae"], 20.0)
        self.assertEqual(metrics["high_mae"], 800.0)
        self.assertEqual(metrics["low_mae"], 170.0)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt((20**2 + 800**2 + 170**2) / 3))
        self.assertEqual(metrics["rows"], 3)


if __name__ == "__main__":
    unittest.main()
