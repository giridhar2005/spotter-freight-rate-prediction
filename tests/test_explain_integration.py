"""Fit the actual frozen blend without using any private assessment rows."""

from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain import TERMS, explain_candidate
from src.models import fit_frozen_candidate

ROOT = Path(__file__).resolve().parents[1]


def synthetic_loads():
    rng = np.random.default_rng(42)
    dates = np.repeat(pd.date_range("2025-01-01", "2025-03-31"), 8)
    size = len(dates)
    locations = np.array([[35, -95], [39, -85], [41, -100], [32, -110], [43, -78]])
    pickup = rng.integers(0, len(locations), size)
    delivery = (pickup + rng.integers(1, len(locations), size)) % len(locations)
    distance = rng.uniform(100, 1800, size)
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], size)
    market = 1 + 0.1 * np.sin(np.arange(size) / 30)
    weight = rng.uniform(18000, 44000, size)
    return pd.DataFrame(
        {
            "load_id": [f"synthetic-{i}" for i in range(size)],
            "date": dates,
            "pickup": [f"city-{i}" for i in pickup],
            "delivery": [f"city-{i}" for i in delivery],
            "pickup_lat": locations[pickup, 0],
            "pickup_lon": locations[pickup, 1],
            "delivery_lat": locations[delivery, 0],
            "delivery_lon": locations[delivery, 1],
            "distance": distance,
            "weight": weight,
            "equipment": equipment,
            "market_index": market,
            "posted_rate": (
                150
                + distance * (1.7 + 0.2 * (equipment == "Reefer") + 0.2 * market)
                + rng.normal(0, 30, size)
            ),
        }
    )


class FrozenBlendExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = synthetic_loads()
        train = data.loc[data.date.lt("2025-03-01")]
        cls.evaluation = data.loc[data.date.ge("2025-03-01")].drop(
            columns="posted_rate"
        )
        cls.context = cls.evaluation[["load_id", "date", "market_index"]].copy()
        cls.model = fit_frozen_candidate(
            train, ROOT / "results/phase3/frozen_candidate.json"
        )

    def test_real_candidate_reconciles_and_is_partition_invariant(self):
        result = explain_candidate(
            self.model, self.evaluation, market_context=self.context
        )
        expected = self.model.predict(self.evaluation, market_context=self.context)
        np.testing.assert_allclose(result.predicted_rate, expected)
        np.testing.assert_allclose(result[TERMS].sum(axis=1), expected)
        subset = self.evaluation.iloc[[21, 0, 9]]
        partition = explain_candidate(self.model, subset, market_context=self.context)
        pd.testing.assert_frame_equal(
            partition, result.loc[subset.index], check_exact=False, atol=1e-7
        )

    def test_each_component_is_floored_before_averaging(self):
        model = deepcopy(self.model)
        model.components[0].estimator[-1].intercept_ -= 1e5
        row = self.evaluation.iloc[[0]]
        first = model.components[0].predict_raw(row, market_context=self.context)[0]
        second = model.components[1].predict(row, market_context=self.context)[0]
        self.assertLess(first, 1)
        self.assertGreater(second, 1)
        result = explain_candidate(model, row, market_context=self.context).iloc[0]
        self.assertAlmostEqual(result["positive_price_floor"], 0.5 * (1 - first))
        self.assertAlmostEqual(result["predicted_rate"], 0.5 * (1 + second))

    def test_market_context_is_required(self):
        with self.assertRaisesRegex(ValueError, "complete unlabeled market context"):
            explain_candidate(self.model, self.evaluation.iloc[:1])


if __name__ == "__main__":
    unittest.main()
