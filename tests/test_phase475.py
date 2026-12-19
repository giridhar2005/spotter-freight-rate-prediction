"""Blind-deployment audit guards and metrics."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.phase475_audit import (
    block_ci,
    read_development,
    score_metrics,
    stratified_ap_intervals,
    vector_haversine,
)


class Phase475Tests(unittest.TestCase):
    def test_development_reader_stops_before_holdout(self):
        data = read_development()
        self.assertEqual(len(data), 38_477)
        self.assertEqual(data.date.max(), pd.Timestamp("2025-08-31"))

    def test_metrics_and_time_block_interval(self):
        dates = pd.Series(np.repeat(pd.date_range("2025-05-01", periods=21), 2))
        delta = np.full(len(dates), 7.0)
        self.assertEqual(block_ci(dates, delta, reps=100), (7.0, 7.0))
        result = score_metrics(
            pd.Series([1000.0, 2000.0]),
            np.array([1010.0, 2020.0]),
            pd.Series([500.0, 1000.0]),
        )
        self.assertEqual(result["mae"], 15.0)
        self.assertEqual(result["signed_bias"], 15.0)

    def test_broadcast_distance_and_development_scope(self):
        distance = vector_haversine([38.0, 41.0], [-85.0, -84.0], 38.0, -85.0)
        self.assertAlmostEqual(distance[0], 0.0)
        self.assertGreater(distance[1], 200)

    def test_stratified_ap_uncertainty_is_deterministic(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
        score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
        distance = np.array([0.8, 0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
        first = stratified_ap_intervals(y, score, distance, reps=100)
        self.assertEqual(first, stratified_ap_intervals(y, score, distance, reps=100))


if __name__ == "__main__":
    unittest.main()
