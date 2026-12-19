"""Data-independent checks for explanations and published output integrity."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import score
from src.explain import TERMS, grouped_terms

ROOT = Path(__file__).resolve().parents[1]


class ExplanationMathTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.design = pd.DataFrame(
            rng.normal(size=(180, 5)),
            columns=[
                "distance_kmi",
                "distance_weight",
                "distance_market_prior7",
                "distance_mean_lat_sq",
                "distance_weekday_1",
            ],
        )
        self.rates = 800 + self.design @ np.array([400, 20, 30, -15, 10])

    def test_linear_and_robust_groups_reconcile(self):
        for regressor in (LinearRegression(), HuberRegressor(max_iter=1000)):
            with self.subTest(regressor=type(regressor).__name__):
                pipeline = make_pipeline(StandardScaler(), regressor)
                pipeline.fit(self.design, self.rates)
                terms = grouped_terms(pipeline, self.design)
                self.assertEqual(terms.columns.tolist(), TERMS)
                np.testing.assert_allclose(
                    terms.sum(axis=1), np.maximum(pipeline.predict(self.design), 1)
                )
                expected = pipeline[0].transform(self.design) * pipeline[-1].coef_
                np.testing.assert_allclose(terms["market"], expected[:, 2])
                np.testing.assert_allclose(terms["geography"], expected[:, 3])
                np.testing.assert_allclose(terms["reference"], pipeline[-1].intercept_)

    def test_floor_is_included_as_a_separate_dollar_term(self):
        pipeline = make_pipeline(StandardScaler(), LinearRegression())
        pipeline.fit(self.design, self.rates)
        row = self.design.iloc[[0]].copy()
        row["distance_kmi"] = -10.0
        raw = pipeline.predict(row)[0]
        self.assertLess(raw, 1)
        terms = grouped_terms(pipeline, row).iloc[0]
        self.assertAlmostEqual(terms.positive_price_floor, 1 - raw)
        self.assertAlmostEqual(terms.sum(), 1.0)

    def test_unknown_feature_rejected(self):
        unknown = self.design.rename(columns={"distance_kmi": "unassigned"})
        pipeline = make_pipeline(StandardScaler(), LinearRegression()).fit(
            unknown, self.rates
        )
        with self.assertRaisesRegex(ValueError, "exactly one group"):
            grouped_terms(pipeline, unknown)


class PublishedOutputTests(unittest.TestCase):
    def test_frozen_hashes_and_official_schema(self):
        summary = json.loads(
            (ROOT / "results/phase5/prediction_summary.json").read_text()
        )
        config = ROOT / "results/phase3/frozen_candidate.json"
        self.assertEqual(
            hashlib.sha256(config.read_bytes()).hexdigest(),
            summary["frozen_config_sha256"],
        )
        for name, expected in summary["prediction_files"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / "outputs" / name).read_bytes()).hexdigest(),
                expected,
            )
        predictions = pd.read_csv(ROOT / "outputs/validation_predictions.csv")
        score.validate_predictions(predictions)
        chart = pd.read_csv(ROOT / "outputs/december_chart_inputs.csv")
        score.validate_december(chart)


if __name__ == "__main__":
    unittest.main()
