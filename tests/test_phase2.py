"""Phase 2 invariants, independent numerical checks, and figure-source checks."""

from __future__ import annotations

import bisect
import csv
import json
import math
import statistics
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

from src.phase2_eda import ROOT, load_analysis_data, population_stability
from src.phase2_experiments import (
    FEATURES,
    error_metrics,
    prepare_design,
    selection_folds,
)
from src.phase2_figures import (
    distance_figure,
    experiment_figure,
    geography_figure,
    stability_figure,
    tail_figure,
)

RESULTS = ROOT / "results" / "phase2"


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


def independent_rows():
    """Parse prices from January–August only, using the standard library."""
    with (ROOT / "train-test.csv").open(newline="") as stream:
        rows = []
        for record in csv.DictReader(stream):
            if record["date"] >= "2025-09-01":
                break
            record["distance"] = float(record["distance"])
            record["posted_rate"] = float(record["posted_rate"])
            record["rpm"] = record["posted_rate"] / record["distance"]
            record["quote_signal"] = float(record["quote_signal"])
            rows.append(record)
    return rows


def independent_haversine(a, b):
    lon1, lat1 = map(math.radians, a)
    lon2, lat2 = map(math.radians, b)
    # Spherical cosine rule is independent of the audit's haversine implementation.
    cosine = math.sin(lat1) * math.sin(lat2) + math.cos(lat1) * math.cos(
        lat2
    ) * math.cos(lon2 - lon1)
    return 3958.7613 * math.acos(max(-1.0, min(1.0, cosine)))


class ScopeAndPreparationTests(unittest.TestCase):
    def test_holdout_label_is_not_parsed_or_returned(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache" / "tmp") as directory:
            path = Path(directory)
            (path / "train-test.csv").write_text(
                "load_id,date,distance,posted_rate\n"
                "A,2025-08-01,70,140\nB,2025-08-31,100,200\n"
                "C,2025-09-01,200,DO_NOT_PARSE\n"
            )
            (path / "validation.csv").write_text(
                "load_id,date,distance\nD,2025-11-01,300\n"
            )
            selection, holdout, final = load_analysis_data(path)
            self.assertEqual(selection.posted_rate.tolist(), [140, 200])
            self.assertEqual(holdout.load_id.tolist(), ["C"])
            self.assertNotIn("posted_rate", holdout)
            self.assertNotIn("posted_rate", final)
            (path / "train-test.csv").write_text(
                "load_id,date,distance,posted_rate\nC,2025-09-01,200,DO_NOT_PARSE\nA,2025-08-01,70,140\n"
            )
            with self.assertRaises(ValueError):
                load_analysis_data(path)

    def test_expanding_folds_disjoint_and_holdout_rejected(self):
        selection, holdout, _ = load_analysis_data(ROOT)
        counts = []
        for fold, train, evaluation in selection_folds(selection):
            self.assertLess(train.date.max(), evaluation.date.min())
            self.assertTrue(set(train.load_id).isdisjoint(evaluation.load_id))
            self.assertEqual(
                evaluation.date.dt.strftime("%Y-%m").unique().tolist(), [fold]
            )
            counts.append((len(train), len(evaluation)))
        self.assertEqual(
            counts, [(19110, 4913), (24023, 4783), (28806, 4912), (33718, 4759)]
        )
        with self.assertRaises(ValueError):
            list(selection_folds(pd.concat([selection, holdout])))

    def test_weight_fallback_daily_market_and_excluded_columns(self):
        def frame(dates, weight, market):
            size = len(dates)
            return pd.DataFrame(
                {
                    "date": pd.to_datetime(dates),
                    "distance": [1000.0] * size,
                    "equipment": ["Dry Van"] * size,
                    "weight": weight,
                    "market_index": market,
                    "pickup_lat": [35.0] * size,
                    "pickup_lon": [-95.0] * size,
                    "delivery_lat": [39.0] * size,
                    "delivery_lon": [-85.0] * size,
                    "quote_signal": [9.0] * size,
                    "posted_rate": [1000.0] * size,
                    "load_id": [f"ID-{i}" for i in range(size)],
                }
            )

        train = frame(
            ["2025-01-01"] * 3, [20000.0, -40000.0, np.nan], [0.7, 0.9, np.nan]
        )
        evaluation = frame(
            ["2025-05-01"] * 3 + ["2025-05-02"],
            [np.nan, -50000.0, 10000.0, np.nan],
            [1.2, 1.4, np.nan, np.nan],
        )
        x_train, x_eval = prepare_design(train, evaluation)
        np.testing.assert_allclose(x_eval.weight_10klb, [-0.2, 1.8, -2.2, -0.2])
        np.testing.assert_allclose(x_eval.market_daily, [0.3, 0.3, 0.3, -0.2])
        np.testing.assert_allclose(x_eval.weight_negative, [0, 1, 0, 0])
        np.testing.assert_allclose(x_eval.weight_missing, [1, 0, 0, 1])
        mutated = evaluation.assign(
            posted_rate=999999, quote_signal=-9999, load_id="changed"
        )
        repeat_train, repeat_eval = prepare_design(train, mutated)
        pd.testing.assert_frame_equal(x_train, repeat_train)
        pd.testing.assert_frame_equal(x_eval, repeat_eval)
        changed_eval = evaluation.assign(weight=47500.0, market_index=5.0)
        stable_train, _ = prepare_design(train, changed_eval)
        pd.testing.assert_frame_equal(x_train, stable_train)
        self.assertTrue(
            {"quote_signal", "posted_rate", "load_id"}.isdisjoint(x_train.columns)
        )
        for columns in FEATURES.values():
            self.assertTrue(set(columns).issubset(x_train.columns))
        # Both directions produce the same symmetric coordinate representation.
        swapped = evaluation.assign(
            pickup_lat=evaluation.delivery_lat,
            pickup_lon=evaluation.delivery_lon,
            delivery_lat=evaluation.pickup_lat,
            delivery_lon=evaluation.pickup_lon,
        )
        _, swapped_design = prepare_design(train, swapped)
        np.testing.assert_allclose(
            x_eval[["mean_lat", "mean_lon"]], swapped_design[["mean_lat", "mean_lon"]]
        )

    def test_diagnostic_artifact_integrity(self):
        summary = json.loads((RESULTS / "summary.json").read_text())
        self.assertEqual(summary["diagnostic_configuration"]["feature_sets"], FEATURES)
        scores = table("diagnostic_metrics")
        self.assertEqual(scores.model.nunique(), len(FEATURES) + 1)
        self.assertEqual(len(scores), 5 * (len(FEATURES) + 1))
        self.assertEqual(int(scores.nonpositive_predictions.sum()), 0)
        self.assertEqual(
            scores.query("fold == 'pooled'").rows.unique().tolist(), [19367]
        )
        folds = scores[scores.fold.ne("pooled")]
        trimmed = folds[folds.model.eq("curve_market_trim_huber")]
        self.assertTrue(trimmed.fit_rows.lt(trimmed.train_rows).all())
        untrimmed = folds[folds.model.ne("curve_market_trim_huber")]
        self.assertTrue(untrimmed.fit_rows.eq(untrimmed.train_rows).all())
        runtime = table("diagnostic_runtimes")
        self.assertEqual(len(runtime), len(folds) + 22)
        self.assertTrue(runtime.fit_predict_seconds.gt(0).all())
        self.assertTrue(np.isfinite(runtime.fit_predict_seconds).all())

    def test_metrics_and_psi(self):
        values = error_metrics([100.0, 200.0], [90.0, 220.0])
        self.assertEqual(values["mae"], 15.0)
        self.assertAlmostEqual(values["rmse"], math.sqrt(250))
        self.assertEqual(values["mape_pct"], 10.0)
        self.assertEqual(values["mean_signed_error"], 5.0)
        reference = np.arange(100.0)
        self.assertAlmostEqual(population_stability(reference, reference), 0)
        self.assertGreater(population_stability(reference, reference + 100), 1)
        self.assertTrue(math.isnan(population_stability([1, 1], [1, 2])))


class IndependentStatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = independent_rows()
        cls.summary = json.loads((RESULTS / "summary.json").read_text())

    def test_raw_counts_tail_distance_and_quote(self):
        rows = self.rows
        self.assertEqual(len(rows), self.summary["scope"]["selection_rows"])
        high = [row for row in rows if row["rpm"] > 5]
        low = [row for row in rows if row["rpm"] < 0.5]
        self.assertEqual(len(high), self.summary["scope"]["selection_high_rpm_rows"])
        self.assertEqual(len(low), self.summary["scope"]["selection_low_rpm_rows"])
        self.assertEqual(len({(r["pickup"], r["delivery"]) for r in high}), 244)
        short = [
            row["rpm"]
            for row in rows
            if row["equipment"] == "Dry Van" and row["distance"] < 150
        ]
        long = [
            row["rpm"]
            for row in rows
            if row["equipment"] == "Dry Van" and row["distance"] >= 2200
        ]
        price = table("distance_economics").set_index(["equipment", "distance_band"])
        self.assertAlmostEqual(
            statistics.median(short), price.loc[("Dry Van", "<150"), "rpm_median"]
        )
        self.assertAlmostEqual(
            statistics.median(long), price.loc[("Dry Van", "2200+"), "rpm_median"]
        )
        tails = table("tail_summary").set_index("tail")
        self.assertAlmostEqual(
            statistics.median(r["rpm"] for r in high),
            tails.loc["high_gt5", "rpm_median"],
        )
        self.assertAlmostEqual(
            100 * sum(r["distance"] < 300 for r in high) / len(high),
            tails.loc["high_gt5", "short_lt300_pct"],
        )
        central_by_lane = defaultdict(list)
        for row in rows:
            if 0.5 <= row["rpm"] <= 5:
                central_by_lane[
                    (row["pickup"], row["delivery"], row["equipment"])
                ].append(row["rpm"])
        ratios = []
        for row in high:
            peers = central_by_lane[(row["pickup"], row["delivery"], row["equipment"])]
            if len(peers) >= 3:
                ratios.append(row["rpm"] / statistics.median(peers))
        self.assertEqual(len(ratios), tails.loc["high_gt5", "matched_peer_rows"])
        self.assertAlmostEqual(
            statistics.median(ratios), tails.loc["high_gt5", "rpm_peer_ratio_median"]
        )
        quote = table("monthly_associations").set_index("month")
        for month in quote.index:
            group = [r for r in rows if r["date"].startswith(month)]
            filtered = [r for r in group if r["rpm"] <= 5]
            self.assertAlmostEqual(
                statistics.correlation(
                    [r["rpm"] for r in group], [r["quote_signal"] for r in group]
                ),
                quote.loc[month, "quote_rpm_pearson"],
            )
            self.assertAlmostEqual(
                statistics.correlation(
                    [r["rpm"] for r in filtered], [r["quote_signal"] for r in filtered]
                ),
                quote.loc[month, "quote_rpm_pearson_le5"],
            )

    def test_shift_and_december_market(self):
        with (ROOT / "validation.csv").open(newline="") as source:
            incoming = list(csv.DictReader(source))
        a = np.sort([float(r["market_index"]) for r in self.rows if r["market_index"]])
        b = np.sort([float(r["market_index"]) for r in incoming if r["market_index"]])
        # Integrate absolute empirical-CDF difference directly rather than
        # reusing the analysis's scipy Wasserstein routine.
        points = np.unique(np.concatenate([a, b]))
        cdf_a = np.searchsorted(a, points[:-1], side="right") / len(a)
        cdf_b = np.searchsorted(b, points[:-1], side="right") / len(b)
        distance = np.sum(np.diff(points) * np.abs(cdf_a - cdf_b))
        shift = (
            table("numeric_shift")
            .set_index(["comparison", "feature"])
            .loc[("Jan–Aug vs Nov–Dec", "market_index")]
        )
        self.assertAlmostEqual(statistics.median(a), shift.ref_median)
        self.assertAlmostEqual(statistics.median(b), shift.cmp_median)
        self.assertAlmostEqual(distance, shift.wasserstein)
        edges = sorted(
            {float(np.quantile(a, i / 10)) for i in range(1, 10)} - {a[0], a[-1]}
        )
        count_a, count_b = [0.5] * (len(edges) + 1), [0.5] * (len(edges) + 1)
        for value in a:
            count_a[bisect.bisect_right(edges, value)] += 1
        for value in b:
            count_b[bisect.bisect_right(edges, value)] += 1
        psi = 0.0
        for ca, cb in zip(count_a, count_b):
            pa, pb = ca / sum(count_a), cb / sum(count_b)
            psi += (pb - pa) * math.log(pb / pa)
        self.assertAlmostEqual(psi, shift.psi)
        boundaries = table("weight_boundaries").set_index("period")
        for label, rows in (("selection", self.rows), ("final_features", incoming)):
            weights = [abs(float(r["weight"])) for r in rows if r["weight"]]
            self.assertEqual(weights.count(47500), boundaries.loc[label, "at_47500"])
            self.assertEqual(weights.count(5000), boundaries.loc[label, "at_5000"])
        self.assertAlmostEqual(
            100 * (len(incoming) - len(b)) / len(incoming), shift.cmp_missing_pct
        )
        date_values = defaultdict(list)
        for row in incoming:
            if row["date"].startswith("2025-12") and row["market_index"]:
                date_values[row["date"]].append(float(row["market_index"]))
        support = self.summary["december_support"]
        self.assertEqual(len(date_values), support["observed_market_dates"])
        self.assertEqual(
            min(map(len, date_values.values())),
            support["min_observed_market_count_per_date"],
        )
        self.assertAlmostEqual(
            min(map(statistics.median, date_values.values())),
            support["december_daily_market_min"],
        )

    def test_route_coverage_nearest_cities_and_stress_membership(self):
        rows = self.rows
        known = {}
        for row in rows:
            for side in ("pickup", "delivery"):
                known[row[side]] = float(row[f"{side}_lon"]), float(row[f"{side}_lat"])
        lanes = {(r["pickup"], r["delivery"]) for r in rows}
        lane_equipment = {(r["pickup"], r["delivery"], r["equipment"]) for r in rows}
        with (ROOT / "validation.csv").open(newline="") as source:
            final = list(csv.DictReader(source))
        unseen = [r for r in final if {r["pickup"], r["delivery"]} - known.keys()]
        coverage = table("route_coverage").set_index("period").loc["Nov–Dec features"]
        self.assertEqual(len(unseen), coverage.rows_unseen_city)
        self.assertEqual(
            sum((r["pickup"], r["delivery"]) not in lanes for r in final),
            coverage.rows_unseen_lane,
        )
        self.assertEqual(
            sum(
                (r["pickup"], r["delivery"], r["equipment"]) not in lane_equipment
                for r in final
            ),
            coverage.rows_unseen_lane_equipment,
        )
        hull = ConvexHull(np.array(list(known.values())))
        for row in table("unseen_cities").itertuples():
            point = (row.lon, row.lat)
            nearest = min(
                known, key=lambda city: independent_haversine(point, known[city])
            )
            self.assertEqual(nearest, row.nearest_city)
            self.assertAlmostEqual(
                independent_haversine(point, known[nearest]),
                row.nearest_miles,
                places=6,
            )
            inside = np.all(
                hull.equations[:, :2] @ point + hull.equations[:, 2] <= 1e-8
            )
            self.assertEqual(inside, row.inside_coordinate_hull)
        stress = self.summary["city_stress"]
        training = [r for r in rows if r["date"] < "2025-08-01"]
        candidate_cities = sorted(
            {r[side] for r in training for side in ("pickup", "delivery")}
        )
        expected = sorted(
            np.random.default_rng(42)
            .choice(candidate_cities, 8, replace=False)
            .tolist()
        )
        self.assertEqual(expected, stress["held_cities"])
        held = set(expected)
        retained = [r for r in training if not ({r["pickup"], r["delivery"]} & held)]
        self.assertTrue(
            all(not ({r["pickup"], r["delivery"]} & held) for r in retained)
        )
        self.assertEqual(len(retained), stress["train_rows"])
        self.assertEqual(
            sum(
                r["date"].startswith("2025-08")
                and bool({r["pickup"], r["delivery"]} & held)
                for r in rows
            ),
            stress["held_city_eval_rows"],
        )

        peripheral = self.summary["peripheral_stress"]
        prior_coordinates = {city: known[city] for city in candidate_cities}
        hull = ConvexHull(np.array(list(prior_coordinates.values())))
        outer = {list(prior_coordinates)[i] for i in hull.vertices}
        self.assertEqual(outer, set(peripheral["held_cities"]))
        self.assertEqual(
            len([r for r in training if not ({r["pickup"], r["delivery"]} & outer)]),
            peripheral["train_rows"],
        )
        self.assertFalse(table("peripheral_unseen_cities").inside_coordinate_hull.any())

    def test_baseline_metrics_recalculated_without_model_code(self):
        scores = table("diagnostic_metrics").set_index(["model", "fold"])
        all_actual, all_pred = [], []
        for month in ("2025-05", "2025-06", "2025-07", "2025-08"):
            rpm = defaultdict(list)
            for row in self.rows:
                if row["date"][:7] < month:
                    rpm[row["equipment"]].append(row["rpm"])
            medians = {
                equipment: statistics.median(values)
                for equipment, values in rpm.items()
            }
            evaluation = [r for r in self.rows if r["date"].startswith(month)]
            actual = [r["posted_rate"] for r in evaluation]
            predicted = [medians[r["equipment"]] * r["distance"] for r in evaluation]
            self.assertAlmostEqual(
                mean_absolute_error(actual, predicted),
                scores.loc[("equipment_rpm", month), "mae"],
            )
            all_actual.extend(actual)
            all_pred.extend(predicted)
        self.assertAlmostEqual(
            mean_absolute_error(all_actual, all_pred),
            scores.loc[("equipment_rpm", "pooled"), "mae"],
        )

    def test_key_diagnostic_metrics_and_tail_decomposition(self):
        selection, _, _ = load_analysis_data(ROOT)
        scores = table("diagnostic_metrics").set_index(["model", "fold"])
        collected = defaultdict(list)
        for month in range(5, 9):
            start = pd.Timestamp(2025, month, 1)
            end = start + pd.offsets.MonthBegin(1)
            train = selection[selection.date < start]
            evaluation = selection[(selection.date >= start) & (selection.date < end)]
            x_train, x_eval = prepare_design(train, evaluation)
            for name in (
                "geo_market_huber",
                "curve_geo_market_huber",
                "curve_geo_market_ols",
            ):
                columns = FEATURES[name]
                scaler = StandardScaler().fit(x_train[columns])
                model = (
                    LinearRegression()
                    if name.endswith("_ols")
                    else HuberRegressor(
                        epsilon=1.35, alpha=0.01, max_iter=1000, tol=1e-5
                    )
                )
                model.fit(
                    scaler.transform(x_train[columns]), train.posted_rate.to_numpy()
                )
                pred = model.predict(scaler.transform(x_eval[columns]))
                actual = evaluation.posted_rate.to_numpy()
                result = scores.loc[(name, start.strftime("%Y-%m"))]
                self.assertAlmostEqual(
                    mean_absolute_error(actual, pred), result.mae, places=8
                )
                self.assertAlmostEqual(
                    root_mean_squared_error(actual, pred), result.rmse, places=8
                )
                self.assertAlmostEqual(
                    median_absolute_error(actual, pred), result.median_ae, places=8
                )
                collected[name].append((actual, pred, evaluation.distance.to_numpy()))
        for name, folds in collected.items():
            actual, pred, distance = (np.concatenate(col) for col in zip(*folds))
            self.assertAlmostEqual(
                mean_absolute_error(actual, pred),
                scores.loc[(name, "pooled"), "mae"],
                places=8,
            )
            if name == "geo_market_huber":
                high = actual / distance > 5
                absolute = np.abs(pred - actual)
                squared = (pred - actual) ** 2
                tails = table("tail_oof_errors").set_index("tail").loc["high_gt5"]
                self.assertAlmostEqual(
                    100 * absolute[high].sum() / absolute.sum(),
                    tails.absolute_error_pct,
                )
                self.assertAlmostEqual(
                    100 * squared[high].sum() / squared.sum(), tails.squared_error_pct
                )

    def test_independent_directional_repeat(self):
        selection, _, _ = load_analysis_data(ROOT)
        city_groups = defaultdict(list)
        pairs = defaultdict(list)
        full_pairs = defaultdict(list)
        market_groups = defaultdict(list)
        for month in range(5, 9):
            start = pd.Timestamp(2025, month, 1)
            end = start + pd.offsets.MonthBegin(1)
            train = selection[selection.date < start]
            evaluation = selection[(selection.date >= start) & (selection.date < end)]
            x_train, x_eval = prepare_design(train, evaluation)
            cols = FEATURES["day_market_huber"]
            scaler = StandardScaler().fit(x_train[cols])
            model = HuberRegressor(epsilon=1.35, alpha=0.01, max_iter=1000, tol=1e-5)
            model.fit(scaler.transform(x_train[cols]), train.posted_rate)
            prediction = model.predict(scaler.transform(x_eval[cols]))
            residuals = (evaluation.posted_rate - prediction) / evaluation.distance
            day_index = evaluation.groupby("date").market_index.transform("median")
            half = "early" if month <= 6 else "late"
            for row, residual, market in zip(
                evaluation.itertuples(), residuals, day_index
            ):
                for side in ("pickup", "delivery"):
                    city = getattr(row, side)
                    city_groups[(side, city, half)].append(residual)
                    regime = (
                        "low" if market < 1 else "high" if market >= 1.15 else "middle"
                    )
                    market_groups[(side, city, regime)].append(residual)
                a, b = sorted([row.pickup, row.delivery])
                direction = "ab" if row.pickup == a else "ba"
                pairs[(a, b, direction, half)].append(residual)
                full_pairs[(a, b, direction)].append(residual)
        info = self.summary["directional_pricing"]
        cities = sorted(set(selection.pickup) | set(selection.delivery))
        for side in ("pickup", "delivery"):
            early = [
                statistics.median(city_groups[(side, city, "early")]) for city in cities
            ]
            late = [
                statistics.median(city_groups[(side, city, "late")]) for city in cities
            ]
            self.assertAlmostEqual(
                spearmanr(early, late).statistic,
                info["city_residual_rank_repeat_spearman"][side],
            )
            supported = [
                c
                for c in cities
                if min(
                    len(market_groups[(side, c, "low")]),
                    len(market_groups[(side, c, "high")]),
                )
                >= 20
            ]
            lo = [statistics.median(market_groups[(side, c, "low")]) for c in supported]
            hi = [
                statistics.median(market_groups[(side, c, "high")]) for c in supported
            ]
            self.assertEqual(
                len(supported),
                info["city_market_regime_repeat"][side]["supported_cities"],
            )
            self.assertAlmostEqual(
                spearmanr(lo, hi).statistic,
                info["city_market_regime_repeat"][side]["rank_spearman"],
            )
        gaps, first, last = [], [], []
        for a, b in sorted({(a, b) for a, b, _ in full_pairs}):
            ab, ba = full_pairs[(a, b, "ab")], full_pairs[(a, b, "ba")]
            if min(len(ab), len(ba)) < 4:
                continue
            gaps.append(abs(statistics.median(ab) - statistics.median(ba)))
            if all(
                len(pairs[(a, b, d, h)]) >= 2
                for d in ("ab", "ba")
                for h in ("early", "late")
            ):
                first.append(
                    statistics.median(pairs[(a, b, "ab", "early")])
                    - statistics.median(pairs[(a, b, "ba", "early")])
                )
                last.append(
                    statistics.median(pairs[(a, b, "ab", "late")])
                    - statistics.median(pairs[(a, b, "ba", "late")])
                )
        self.assertEqual(len(gaps), info["supported_reverse_pairs"])
        self.assertEqual(len(first), info["pairs_supported_in_both_halves"])
        self.assertAlmostEqual(
            statistics.median(gaps), info["median_absolute_directional_gap_rpm"]
        )
        self.assertAlmostEqual(
            np.mean(np.sign(first) == np.sign(last)), info["sign_agreement"]
        )
        self.assertAlmostEqual(
            spearmanr(first, last).statistic, info["half_delta_spearman"]
        )


class FigureSourceTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_distance_lines(self):
        data = table("distance_economics")
        fig = distance_figure(data)
        for ax, metric in zip(fig.axes, ("rate_median", "rpm_median")):
            for line in ax.lines:
                source = data[data.equipment.eq(line.get_label())].sort_values(
                    "distance_median"
                )
                np.testing.assert_allclose(line.get_xdata(), source.distance_median)
                np.testing.assert_allclose(line.get_ydata(), source[metric])

    def test_stability_lines_and_market_band(self):
        associations, market = table("monthly_associations"), table("monthly_market")
        fig = stability_figure(associations, market)
        np.testing.assert_allclose(
            fig.axes[0].lines[1].get_ydata(), associations.quote_rpm_pearson
        )
        np.testing.assert_allclose(
            fig.axes[0].lines[2].get_ydata(), associations.quote_rpm_pearson_le5
        )
        np.testing.assert_allclose(
            fig.axes[1].lines[0].get_ydata(), market.market_median
        )
        vertices = fig.axes[1].collections[0].get_paths()[0].vertices
        for i, (lo, hi) in enumerate(zip(market.market_q10, market.market_q90)):
            values = vertices[np.isclose(vertices[:, 0], i), 1]
            self.assertAlmostEqual(values.min(), lo)
            self.assertAlmostEqual(values.max(), hi)

    def test_tail_bars(self):
        distance, errors = table("tail_by_distance"), table("tail_oof_errors")
        fig = tail_figure(distance, errors)
        np.testing.assert_allclose(
            [bar.get_height() for bar in fig.axes[0].patches], distance.high_pct
        )
        self.assertEqual(len(fig.axes[1].containers), 2)
        for container, label in zip(fig.axes[1].containers, ("high_gt5", "low_lt0p5")):
            row = errors.set_index("tail").loc[label]
            np.testing.assert_allclose(
                [bar.get_height() for bar in container],
                row[["row_pct", "absolute_error_pct", "squared_error_pct"]].astype(
                    float
                ),
            )

    def test_geography_coordinates_and_distances(self):
        known, unseen = table("known_city_coordinates"), table("unseen_cities")
        fig = geography_figure(known, unseen)
        ax = fig.axes[0]
        np.testing.assert_allclose(
            ax.collections[0].get_offsets(), known[["lon", "lat"]]
        )
        np.testing.assert_allclose(
            ax.collections[1].get_offsets(), unseen[["lon", "lat"]]
        )
        for line, row in zip(ax.lines[1:], unseen.itertuples()):
            np.testing.assert_allclose(line.get_xdata(), [row.lon, row.nearest_lon])
            np.testing.assert_allclose(line.get_ydata(), [row.lat, row.nearest_lat])
        np.testing.assert_allclose(
            [bar.get_width() for bar in fig.axes[1].patches],
            unseen.sort_values("nearest_miles").nearest_miles,
        )

    def test_experiment_lines(self):
        scores = table("diagnostic_metrics")
        fig = experiment_figure(scores)
        names = (
            "equipment_rpm",
            "fixed_distance_huber",
            "curve_geo_date_huber",
            "curve_geo_market_huber",
            "geo_market_tree",
            "curve_geo_market_ols",
        )
        self.assertEqual(len(fig.axes[0].lines), len(names))
        for line, name in zip(fig.axes[0].lines, names):
            expected = scores[
                scores.model.eq(name) & scores.fold.ne("pooled")
            ].sort_values("fold")
            np.testing.assert_allclose(line.get_ydata(), expected.mae)


if __name__ == "__main__":
    unittest.main()
