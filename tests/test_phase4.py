"""Adversarial inference and paired calendar-block bootstrap invariants."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from test_phase3 import fixture

from src.models import fit_frozen_candidate
from src.phase4_evaluate import BLEND, FROZEN, batch_review, paired_bootstrap


class AdversarialInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fit_frozen_candidate(fixture(), FROZEN)
        cls.frame = fixture().iloc[:6].drop(columns="posted_rate").copy()
        cls.frame["date"] = pd.to_datetime(["2025-09-01"] * 3 + ["2025-09-02"] * 3)
        cls.frame["market_index"] = [0.7, 1.0, 1.4, 0.8, 1.1, 1.6]
        cls.context = cls.frame[["load_id", "date", "market_index"]]
        cls.reference = cls.model.predict(cls.frame, market_context=cls.context)

    def test_order_chunk_and_index_invariance_with_fixed_context(self):
        frame, context = self.frame, self.context
        order = np.array([4, 2, 1, 5, 3, 0])
        altered = frame.iloc[order, ::-1].copy()
        altered.index = [0, 0, 3, 3, 4, 4]  # Not semantic load identifiers.
        np.testing.assert_allclose(
            self.model.predict(altered, market_context=context.iloc[::-1]),
            self.reference[order],
        )
        singleton = np.concatenate(
            [
                self.model.predict(frame.iloc[[i]], market_context=context)
                for i in range(len(frame))
            ]
        )
        np.testing.assert_allclose(singleton, self.reference)
        result = batch_review(self.model, frame, self.reference)
        self.assertTrue(
            result.loc[result.fixed_observed_context, "rows_changed_gt_1_cent"]
            .eq(0)
            .all()
        )
        self.assertTrue(
            result.loc[~result.fixed_observed_context, "rows_changed_gt_1_cent"]
            .gt(0)
            .any()
        )

    def test_schema_and_coordinate_validation(self):
        frame, context = self.frame, self.context
        for kwargs in (
            {"equipment": "Unknown Trailer"},
            {"equipment": None},
            {"distance": 0},
            {"distance": -1},
            {"distance": float("inf")},
            {"distance": np.nan},
            {"pickup_lat": 91},
            {"delivery_lon": -181},
            {"pickup_lat": np.inf},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.model.predict(frame.assign(**kwargs), market_context=context)
        known = frame.drop(
            columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
        )
        np.testing.assert_allclose(
            self.model.predict(known, market_context=context), self.reference
        )
        self.assertTrue(
            np.isfinite(
                self.model.predict(
                    frame.assign(pickup="Unknown City"), market_context=context
                )
            ).all()
        )
        with self.assertRaises(ValueError):
            self.model.predict(
                known.assign(pickup="Unknown City"), market_context=context
            )
        with self.assertRaises(ValueError):
            self.model.predict(frame.drop(columns="distance"), market_context=context)

    def test_optional_columns_and_duplicate_ids(self):
        frame, context = self.frame, self.context
        np.testing.assert_allclose(
            self.model.predict(
                frame.drop(columns=["load_id", "quote_signal"]), market_context=context
            ),
            self.reference,
        )
        absent = self.model.predict(
            frame.drop(columns="weight"), market_context=context
        )
        missing = self.model.predict(
            frame.assign(weight=np.nan), market_context=context
        )
        np.testing.assert_allclose(absent, missing)
        with self.assertRaises(ValueError):
            self.model.predict(
                frame.assign(load_id="duplicate"), market_context=context
            )
        with self.assertRaises(ValueError):
            self.model.predict(frame.assign(load_id=None), market_context=context)
        with self.assertRaises(ValueError):
            self.model.predict(
                frame, market_context=pd.concat([context, context.iloc[:1]])
            )
        with self.assertRaises(ValueError):
            self.model.predict(frame.iloc[:0], market_context=context)

    def test_missing_market_context_and_strict_time_causality(self):
        frame, context = self.frame, self.context
        with self.assertRaises(ValueError):
            self.model.predict(frame.drop(columns="market_index"))
        with self.assertRaises(ValueError):
            self.model.predict(
                frame.drop(columns="market_index"),
                market_context=context.assign(market_index=np.nan),
            )
        degraded = self.model.predict(frame.assign(market_index=np.nan))
        self.assertTrue(np.isfinite(degraded).all())
        self.assertTrue((degraded > 0).all())
        first = frame.date.eq(frame.date.min())
        future = context.assign(
            market_index=context.market_index + 1e4 * context.date.gt(frame.date.min())
        )
        np.testing.assert_allclose(
            self.model.predict(frame.loc[first], market_context=future),
            self.reference[first],
        )


class BootstrapTests(unittest.TestCase):
    def test_paired_calendar_blocks_constant_difference(self):
        dates = pd.Series(np.repeat(pd.date_range("2025-09-01", periods=21), 3))
        actual = np.full(len(dates), 1000.0)
        distance = np.full(len(dates), 500.0)
        predictions = {BLEND: actual + 10, "baseline": actual + 20}
        results = paired_bootstrap(
            actual, distance, dates, predictions, reps=100, block_lengths=(7, 14)
        )
        difference = results[
            (results.comparison == "baseline") & (results.metric == "mae")
        ]
        np.testing.assert_allclose(difference[["point", "ci_lower", "ci_upper"]], -10)
        self.assertTrue(difference.fraction_below_zero.eq(1).all())
        estimate = results[
            (results.comparison == "estimate") & (results.metric == "mae")
        ]
        np.testing.assert_allclose(estimate[["point", "ci_lower", "ci_upper"]], 10)


if __name__ == "__main__":
    unittest.main()
