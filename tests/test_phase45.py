"""Development-only residual discovery and complete-context inference checks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd
from test_phase3 import fixture

from src.models import fit_frozen_candidate
from src.phase4_evaluate import FROZEN
from src.phase45_readiness import (
    geographic_support,
    inference_preflight,
    verify_explicit_context_invariance,
)

ROOT = Path(__file__).resolve().parents[1]


class Phase45ReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fit_frozen_candidate(fixture(), FROZEN)
        cls.batch = fixture().iloc[:6].drop(columns="posted_rate").copy()
        cls.batch["date"] = pd.to_datetime(["2025-09-01"] * 3 + ["2025-09-02"] * 3)
        cls.context = cls.batch[["load_id", "date", "market_index"]].copy()

    def test_residual_pattern_artifacts_are_development_only(self):
        summary = json.loads(
            (ROOT / "results/phase45/residual_tree_summary.json").read_text()
        )
        self.assertEqual(summary["rows"], 19_367)
        self.assertLess(summary["labels_through"], "2025-09-01")
        self.assertEqual(summary["tree"]["max_depth"], 3)
        self.assertEqual(summary["tree"]["min_samples_leaf"], 300)
        self.assertTrue(
            (ROOT / "results/phase45/oof_residual_tree.png").stat().st_size > 0
        )

    def test_complete_batch_preflight_and_explicit_context_invariance(self):
        prediction, report = inference_preflight(
            self.model, self.batch, self.context, self.batch.load_id
        )
        self.assertEqual(len(prediction), 6)
        self.assertTrue(report["expected_ids_match"])
        self.assertTrue(report["prediction_valid"])
        invariance = verify_explicit_context_invariance(
            self.model, self.batch, self.context
        )
        self.assertLessEqual(invariance["max_abs_difference"], 1e-8)

    def test_preflight_rejects_incomplete_ids_or_market_dates(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            inference_preflight(
                self.model, self.batch.iloc[:-1], self.context, self.batch.load_id
            )
        with self.assertRaisesRegex(ValueError, "lacks an observed value"):
            inference_preflight(
                self.model,
                self.batch,
                self.context[self.context.date.eq(self.context.date.min())],
                self.batch.load_id,
            )
        with self.assertRaisesRegex(ValueError, "Explicit observed"):
            inference_preflight(
                self.model, self.batch, pd.DataFrame(), self.batch.load_id
            )

    def test_unknown_city_is_flagged_and_invalid_missing_coordinates_fail(self):
        unknown = self.batch.assign(pickup="New City")
        _, report = inference_preflight(
            self.model, unknown, self.context, unknown.load_id
        )
        self.assertIn("New City", report["unseen_cities"])
        with self.assertRaisesRegex(ValueError, "Missing coordinates"):
            self.model.predict(
                unknown.drop(columns=["pickup_lat", "pickup_lon"]),
                market_context=self.context,
            )

    def test_geography_support_report_marks_unseen_city(self):
        unknown = self.batch.assign(pickup="New City")
        report = geographic_support(fixture(), unknown)
        self.assertEqual(report["unseen_cities"], ["New City"])
        self.assertEqual(report["loads_involving_unseen_city"], len(unknown))


if __name__ == "__main__":
    unittest.main()
