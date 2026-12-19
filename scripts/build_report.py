"""Build the reviewer-facing report from frozen assessment artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib
import pandas as pd
import pymupdf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "spotter_freight_rate_report.pdf"
HOLDOUT_MAE_SVG = ROOT / "results" / "phase6" / "holdout_mae_comparison.svg"
PAGE = pymupdf.Rect(0, 0, 595, 842)
INK = (0.12, 0.15, 0.17)
MUTED = (0.38, 0.42, 0.44)
RULE = (0.82, 0.84, 0.84)
PALE = (0.95, 0.96, 0.95)
ACCENT = (0.02, 0.36, 0.39)
CSS = """
body { font-family: sans-serif; color: #202629; font-size: 10pt; line-height: 1.28; }
p { margin: 0 0 7pt 0; }
h2 { font-size: 13pt; margin: 0 0 7pt 0; color: #202629; font-weight: bold; }
h3 { font-size: 10.5pt; margin: 0 0 5pt 0; color: #202629; font-weight: bold; }
table { border-collapse: collapse; width: 100%; font-size: 8.5pt; }
th { text-align: left; font-weight: bold; background-color: #eef0ef; padding: 5pt; border-bottom: 1px solid #c5c9c9; }
td { padding: 5pt; border-bottom: 1px solid #e0e2e2; vertical-align: top; }
.note { color: #5d6669; font-size: 8pt; }
.callout { background-color: #f1f4f3; padding: 9pt 10pt; }
code { font-family: monospace; font-size: 8.2pt; }
"""
_DOC: pymupdf.Document


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / name)


def read_json(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


def money(value: float, digits: int = 2) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}{chr(36)}{abs(value):,.{digits}f}"


def metric_row(frame: pd.DataFrame, model: str) -> pd.Series:
    match = frame.loc[frame["model"] == model]
    if len(match) != 1:
        raise ValueError(f"Expected one {model!r} row, found {len(match)}")
    return match.iloc[0]


def verify_sources() -> dict[str, object]:
    """Check report values and figures against existing machine-readable results."""
    frozen = read_json("results/phase3/frozen_candidate.json")
    final = read_json("results/phase5/prediction_summary.json")
    phase3 = read_csv("results/phase3/comparison.csv")
    phase4 = read_csv("results/phase4/holdout_metrics.csv")
    phase2_metrics = read_csv("results/phase2/diagnostic_metrics.csv")
    distance_errors = read_csv("results/phase2/diagnostic_distance_errors.csv")
    shifts = read_csv("results/phase2/numeric_shift.csv")
    monthly = read_csv("results/phase2/monthly_associations.csv")
    phase2 = read_json("results/phase2/summary.json")
    segments = read_csv("results/phase4/segments.csv")
    failures = read_csv("results/phase4/failure_register.csv").set_index("id")
    daily = read_csv("results/phase4/daily_error.csv")
    assert frozen["name"] == "economic_blend" and frozen["weights"] == [0.5, 0.5]
    actual_config = hashlib.sha256(
        (ROOT / "results/phase3/frozen_candidate.json").read_bytes()
    ).hexdigest()
    assert final["frozen_config_sha256"] == actual_config
    assert len(phase3) == 61 and len(phase4) == 5
    assert final["validation_rows"] == 12000 and final["december_rows"] == 31
    dev = metric_row(phase3, "economic_blend")
    hold = metric_row(phase4, "economic_blend")
    holdout_reference = metric_row(phase4, "median_rpm")
    assert abs(dev.mae - frozen["selection"]["pooled_mae"]) < 1e-9
    assert int(hold.rows) == 9523 and int(monthly.rows.sum()) == 38477
    assert int(holdout_reference.rows) == int(hold.rows)
    assert math.isclose(hold.mae, 139.691619, abs_tol=1e-6)
    assert math.isclose(holdout_reference.mae, 229.096573, abs_tol=1e-6)
    market_shift = shifts.loc[
        (shifts.feature == "market_index") & shifts.comparison.str.contains("Nov")
    ].iloc[0]
    weight_shift = shifts.loc[
        (shifts.feature == "weight_abs") & shifts.comparison.str.contains("Nov")
    ].iloc[0]
    assert math.isclose(market_shift.ref_median, 1.12, abs_tol=1e-5)
    assert math.isclose(market_shift.cmp_median, 0.9229, abs_tol=1e-5)
    assert math.isclose(market_shift.wasserstein, 0.195469, abs_tol=1e-6)
    assert math.isclose(market_shift.psi, 4.722942, abs_tol=1e-5)
    assert math.isclose(weight_shift.ref_missing_pct, 0.610754, abs_tol=1e-5)
    assert math.isclose(weight_shift.cmp_missing_pct, 1.375, abs_tol=1e-6)
    quote = monthly.set_index("month")["quote_rpm_pearson"]
    assert quote["2025-01"] > 0 and quote["2025-04"] < 0
    assert quote["2025-06"] > 0 and quote["2025-07"] < 0
    assert abs(quote["2025-08"]) < 0.02
    base = phase2_metrics.loc[
        (phase2_metrics.fold == "pooled") & (phase2_metrics.model == "geo_market_huber")
    ].iloc[0]
    curved = phase2_metrics.loc[
        (phase2_metrics.fold == "pooled")
        & (phase2_metrics.model == "curve_geo_market_huber")
    ].iloc[0]
    short_base = distance_errors.loc[
        (distance_errors.distance_band == "<150")
        & (distance_errors.model == "geo_market_huber")
    ].iloc[0]
    short_curve = distance_errors.loc[
        (distance_errors.distance_band == "<150")
        & (distance_errors.model == "curve_geo_market_huber")
    ].iloc[0]
    assert math.isclose(base.mae, 120.596475, abs_tol=1e-5)
    assert math.isclose(curved.mae, 111.497185, abs_tol=1e-5)
    assert math.isclose(short_base.central_median_signed_error, 94.106456, abs_tol=1e-5)
    assert math.isclose(
        short_curve.central_median_signed_error, -13.782934, abs_tol=1e-5
    )
    assert not any(
        "quote" in column
        for columns in frozen["columns"].values()
        for column in columns
    )
    assert len(daily) == 61 and (daily.bias < 0).all()
    assert phase2["scope"]["selection_high_rpm_rows"] + int(hold.high_rows) == 317
    assert int(hold.high_rows) == 67 and int(hold.low_rows) == 23
    flatbed = segments.loc[
        (segments.dimension == "equipment") & (segments.category == "Flatbed")
    ].iloc[0]
    assert int(flatbed.typical_rows) == 1760
    assert math.isclose(flatbed.typical_mae, 120.340663, abs_tol=1e-5)
    assert "2,701 rows; MAE $248.18" in failures.loc["F3", "evidence"]
    assert "612 rows MAE $173.25" in failures.loc["F7", "evidence"]
    assert phase2["directional_pricing"]["supported_reverse_pairs"] == 879
    assert math.isclose(
        phase2["directional_pricing"]["median_absolute_directional_gap_rpm"],
        0.028258,
        abs_tol=1e-6,
    )
    oof_geo = read_csv("results/phase3/geographic_history_summary.csv")
    assert int(oof_geo.loc[oof_geo.model == "economic_blend", "rows"].iloc[0]) == 8957
    bootstrap = read_csv("results/phase4/bootstrap.csv")
    component_delta = bootstrap.loc[
        (bootstrap.block_days == 7)
        & (bootstrap.comparison == "economic_huber_market_recent")
        & (bootstrap.metric == "mae")
    ].iloc[0]
    assert math.isclose(component_delta.point, 8.934078, abs_tol=1e-5)
    assert math.isclose(component_delta.ci_lower, 6.076048, abs_tol=1e-5)
    assert math.isclose(component_delta.ci_upper, 12.530788, abs_tol=1e-5)
    phase475 = read_csv("results/phase475/experimental_results.csv")
    ap_delta = phase475.loc[
        (phase475.experiment == "exceptional_event_classifier")
        & (phase475.metric == "ap_delta_vs_distance")
    ]
    assert (
        len(ap_delta) == 4
        and (ap_delta.ci_low < 0).all()
        and (ap_delta.ci_high > 0).all()
    )
    peers = phase475.loc[phase475.experiment == "matched_exceptional_price_dispersion"]
    assert set(peers.metric) == {
        "events_with_3plus_comparables",
        "median_comparable_RPM_scaled_MAD",
    }
    matched_high = peers.loc[peers.cohort == "high_gt_5_rpm"]
    assert int(matched_high.iloc[0].value) == 163
    assert math.isclose(matched_high.iloc[1].value, 0.055003, abs_tol=1e-6)
    replay = phase475.loc[
        (phase475.experiment == "historical_replay") & (phase475.metric == "mae")
    ]
    assert len(replay) == 2
    city_stress = phase475.loc[
        (phase475.experiment == "joint_city_temporal")
        & (phase475.metric == "mae_delta")
    ]
    assert len(city_stress) == 2
    assert math.isclose(city_stress.iloc[0].value, 1.537971, abs_tol=1e-5)
    assert math.isclose(city_stress.iloc[1].value, 0.072120, abs_tol=1e-5)
    for name, expected in final["prediction_files"].items():
        actual = hashlib.sha256((ROOT / "outputs" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen prediction checksum mismatch: {name}")
    for name in (
        "scorer_results/candidate_december.png",
        "results/phase475/historical_horizon_error.png",
        "results/phase475/exceptional_event_ap.png",
        "results/phase2/figures/price_distance.png",
    ):
        if not (ROOT / name).is_file():
            raise FileNotFoundError(ROOT / name)
    return {
        "final": final,
        "phase3": phase3,
        "phase4": phase4,
    }


def build_holdout_daily_figure() -> Path:
    daily = read_csv("results/phase4/daily_error.csv")
    output = ROOT / "results/phase6/holdout_daily_bias.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(daily["date"])
    bias = daily["bias"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.2, 2.45), layout="constrained")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(dates, bias, color="#18343d", linewidth=1.5)
    ax.fill_between(dates, bias, 0, color="#dfe8e8", alpha=0.9)
    ax.axhline(0, color="#929b9e", linewidth=0.8)
    ax.set_title(
        "Every holdout day was underpredicted", loc="left", fontsize=11, weight="bold"
    )
    ax.set_ylabel("Mean signed error ($/load)")
    ax.set_xlabel("Prediction date")
    ax.grid(axis="y", color="#e3e6e6", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aeb5b7")
    ax.tick_params(colors="#4b5558", labelsize=8)
    ax.text(
        0.99,
        0.06,
        f"{int((bias < 0).sum())}/{len(bias)} dates below zero",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#4b5558",
    )
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    return output


def holdout_mae_svg() -> str:
    """Render the README's paired holdout comparison from frozen metrics."""
    holdout = read_csv("results/phase4/holdout_metrics.csv")
    blend = metric_row(holdout, "economic_blend")
    reference = metric_row(holdout, "median_rpm")
    if int(blend.rows) != 9523 or int(reference.rows) != 9523:
        raise ValueError("Holdout comparison requires the same 9,523 evaluation rows")

    width, height = 860, 260
    x0, plot_width = 280, 440
    maximum = 250.0
    scale = plot_width / maximum
    grid_top, grid_bottom = 74, 184
    ticks = range(0, 251, 50)
    rows = (
        ("Equipment median RPM reference", float(reference.mae), "#92999b", 104),
        ("Frozen 50/50 economic blend", float(blend.mae), "#176b66", 151),
    )
    improvement = 100 * (1 - float(blend.mae) / float(reference.mae))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Untouched holdout mean absolute error</title>',
        '<desc id="desc">On 9,523 September to October loads, the frozen economic blend has a 139.69 dollar MAE versus 229.10 dollars for the equipment-specific median RPM reference.</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="31" fill="#202629" font-family="Arial, sans-serif" font-size="17" font-weight="700">Untouched holdout · lower is better</text>',
        '<text x="24" y="52" fill="#596367" font-family="Arial, sans-serif" font-size="12">September–October 2025 · same 9,523 loads</text>',
    ]
    for tick in ticks:
        x = x0 + tick * scale
        parts.extend(
            (
                f'<line x1="{x:.1f}" y1="{grid_top}" x2="{x:.1f}" y2="{grid_bottom}" stroke="#e1e4e4" stroke-width="1"/>',
                f'<text x="{x:.1f}" y="205" text-anchor="middle" fill="#596367" font-family="Arial, sans-serif" font-size="11">${tick}</text>',
            )
        )
    for label, value, color, y in rows:
        bar_width = value * scale
        parts.extend(
            (
                f'<text x="24" y="{y + 5}" fill="#202629" font-family="Arial, sans-serif" font-size="13">{label}</text>',
                f'<rect x="{x0}" y="{y - 11}" width="{bar_width:.1f}" height="20" rx="2" fill="{color}"/>',
                f'<text x="{x0 + bar_width + 9:.1f}" y="{y + 5}" fill="#202629" font-family="Arial, sans-serif" font-size="13" font-weight="700">${value:.2f}</text>',
            )
        )
    parts.extend(
        (
            f'<text x="24" y="242" fill="#596367" font-family="Arial, sans-serif" font-size="11">Blend MAE is {improvement:.1f}% lower on this holdout; this is not a hidden-test accuracy estimate.</text>',
            "</svg>",
        )
    )
    return "\n".join(parts) + "\n"


def build_holdout_mae_svg() -> Path:
    HOLDOUT_MAE_SVG.parent.mkdir(parents=True, exist_ok=True)
    HOLDOUT_MAE_SVG.write_text(holdout_mae_svg())
    return HOLDOUT_MAE_SVG


def verify_readme() -> None:
    """Keep README claims and relative links tied to the verified artifacts."""
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text()
    frozen = read_json("results/phase3/frozen_candidate.json")
    final = read_json("results/phase5/prediction_summary.json")
    replay = read_json("results/phase7/reproduction_verification.json")
    holdout_protocol = read_json("results/phase4/verification.json")
    phase3 = read_csv("results/phase3/comparison.csv")
    phase4 = read_csv("results/phase4/holdout_metrics.csv")
    phase3_blend = metric_row(phase3, "economic_blend")
    phase4_blend = metric_row(phase4, "economic_blend")
    phase4_reference = metric_row(phase4, "median_rpm")
    reproduction = read_json("results/phase3/reproduction.json")
    distances = read_csv("results/phase2/distance_economics.csv")
    short_error = read_csv("results/phase2/diagnostic_distance_errors.csv")
    monthly = read_csv("results/phase2/monthly_associations.csv").set_index("month")
    shifts = read_csv("results/phase2/numeric_shift.csv")
    held_city = read_csv("results/phase3/geographic_history_summary.csv")
    phase2_summary = read_json("results/phase2/summary.json")
    daily = read_csv("results/phase4/daily_error.csv")
    bootstrap = read_csv("results/phase4/bootstrap.csv")
    high_tail = float(phase4_blend.high_sse_share_pct)
    dry_short = distances.loc[
        (distances.equipment == "Dry Van") & (distances.distance_band == "<150")
    ].iloc[0]
    dry_long = distances.loc[
        (distances.equipment == "Dry Van") & (distances.distance_band == "2200+")
    ].iloc[0]
    straight = short_error.loc[
        (short_error.model == "geo_market_huber")
        & (short_error.distance_band == "<150")
    ].iloc[0]
    curved = short_error.loc[
        (short_error.model == "curve_geo_market_huber")
        & (short_error.distance_band == "<150")
    ].iloc[0]
    market_shift = shifts.loc[
        (shifts.feature == "market_index") & (shifts.comparison == "Jan–Aug vs Nov–Dec")
    ].iloc[0]
    geo_blend = metric_row(held_city, "economic_blend")
    geo_ols = metric_row(held_city, "economic_ols_market_lag_spatial")
    lgb = metric_row(phase3, "lgb_log_mae_market")
    cat = metric_row(phase3, "cat_rpm_mae_market")
    residual = metric_row(phase3, "cat_residual_mae_market_recent_base")
    huber_holdout = metric_row(phase4, "economic_huber_market_recent")
    baseline_delta = bootstrap.loc[
        (bootstrap.block_days == 7)
        & (bootstrap.comparison == "median_rpm")
        & (bootstrap.metric == "mae")
    ].iloc[0]
    exceptional_pct = (
        100
        * (
            phase2_summary["scope"]["selection_high_rpm_rows"]
            + phase2_summary["scope"]["selection_low_rpm_rows"]
        )
        / phase2_summary["scope"]["selection_rows"]
    )
    expected = (
        f"${phase3_blend.mae:.2f}",
        f"${phase3_blend.rmse:.2f}",
        f"${phase3_blend.typical_mae:.2f}",
        f"${phase4_blend.mae:.2f}",
        f"${phase4_blend.rmse:.2f}",
        f"${phase4_blend.typical_mae:.2f}",
        f"${phase4_reference.mae:.2f}",
        f"{replay['runtime_seconds']:.2f} s",
        f"{reproduction['standard']['configurations_checked']} registered configurations",
        f"{final['validation_rows']:,} ordered predictions",
        f"${dry_short.rpm_median:.2f}/mile",
        f"${dry_long.rpm_median:.2f}/mile",
        f"+${straight.central_median_signed_error:.2f}",
        f"-${abs(curved.central_median_signed_error):.2f}",
        f"{monthly.loc['2025-01', 'quote_rpm_pearson']:.3f}",
        f"{monthly.loc['2025-04', 'quote_rpm_pearson']:.3f}",
        f"{market_shift.ref_median:.4f}",
        f"{market_shift.cmp_median:.4f}",
        f"{market_shift.wasserstein:.4f}",
        f"{market_shift.psi:.2f}",
        f"{len(final['unseen_cities'])} cities",
        f"{final['unseen_city_loads']:,} final loads",
        f"{exceptional_pct:.2f}%",
        f"{int(phase4_blend.high_rows)} high-RPM holdout loads",
        f"{high_tail:.2f}% of squared error",
        f"${geo_blend.mae:.2f} vs ${geo_ols.mae:.2f}",
        f"${cat.mae:.2f}",
        f"${lgb.mae:.2f}",
        f"${residual.mae:.2f}",
        money(float(baseline_delta.point)),
        f"{money(float(baseline_delta.ci_lower))} to {money(float(baseline_delta.ci_upper))}",
        f"${huber_holdout.mae:.2f} MAE",
        money(float(phase4_blend.mean_signed_error)),
    )
    required = (
        *expected,
        "quote_signal",
        "hidden-test accuracy is unknown",
        "complete unlabeled 12,000-row validation batch",
        "results/phase6/holdout_mae_comparison.svg",
    )
    missing = [item for item in required if item.casefold() not in readme.casefold()]
    if missing:
        raise ValueError(f"README is missing source-verified content: {missing}")
    if frozen["weights"] != [0.5, 0.5]:
        raise ValueError("README expects the frozen equal-weight blend")
    if (
        not replay["outputs_match"]
        or replay["frozen_output_hashes"] != final["prediction_files"]
        or replay["replay_output_hashes"] != final["prediction_files"]
    ):
        raise ValueError("README replay claim does not match the frozen output hashes")
    if holdout_protocol["cutpoints"]["unseen_city_count"] != 0:
        raise ValueError("README's unseen-city holdout limitation failed verification")
    if len(daily) != 61 or not (daily.bias < 0).all():
        raise ValueError("README's all-day holdout bias claim failed verification")

    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme)
    for target in links:
        if "://" in target or target.startswith("mailto:"):
            continue
        path = target.split("#", 1)[0]
        if path and not (ROOT / path).exists():
            raise FileNotFoundError(f"Broken README link: {target}")


def verify_readme_visuals() -> None:
    expected_svg = holdout_mae_svg()
    if not HOLDOUT_MAE_SVG.is_file():
        raise FileNotFoundError(HOLDOUT_MAE_SVG)
    if HOLDOUT_MAE_SVG.read_text() != expected_svg:
        raise ValueError("README holdout chart differs from its source metric artifact")


def html_box(
    page: pymupdf.Page,
    rect: tuple[float, float, float, float],
    content: str,
    *,
    size: float = 10,
) -> None:
    spare, scale = page.insert_htmlbox(
        pymupdf.Rect(*rect),
        content,
        css=CSS + f" body {{ font-size: {size}pt; }}",
        scale_low=1,
    )
    if spare < 0 or scale != 1:
        raise RuntimeError(f"Report content does not fit in {rect}: spare={spare}")


def chrome(page: pymupdf.Page, number: int, section: str) -> None:
    page.draw_line((42, 46), (553, 46), color=RULE, width=0.7)
    page.insert_text(
        (42, 36),
        "SPOTTER  /  FREIGHT RATE PREDICTION",
        fontname="hebo",
        fontsize=8,
        color=INK,
    )
    remaining = page.insert_textbox(
        (440, 27, 553, 41),
        section.upper(),
        fontname="helv",
        fontsize=7.5,
        color=MUTED,
        align=pymupdf.TEXT_ALIGN_RIGHT,
    )
    if remaining < 0:
        raise RuntimeError(f"Running header does not fit: {section}")
    page.draw_line((42, 806), (553, 806), color=RULE, width=0.7)
    page.insert_text(
        (42, 823),
        "TECHNICAL ASSESSMENT  /  19 DEC 2026",
        fontname="helv",
        fontsize=7.5,
        color=MUTED,
    )
    page.insert_textbox(
        (500, 812, 553, 827),
        f"{number:02d}  /  06",
        fontname="hebo",
        fontsize=8,
        color=INK,
        align=pymupdf.TEXT_ALIGN_RIGHT,
    )


def title(page: pymupdf.Page, headline: str, subtitle: str) -> None:
    remaining = page.insert_textbox(
        (42, 70, 553, 112),
        headline,
        fontname="hebo",
        fontsize=22,
        color=INK,
        lineheight=1.05,
    )
    if remaining < 0:
        raise RuntimeError(f"Page title does not fit: {headline}")
    subtitle_space = page.insert_textbox(
        (42, 114, 553, 143),
        subtitle,
        fontname="helv",
        fontsize=9.5,
        color=MUTED,
        lineheight=1.15,
    )
    if subtitle_space < 0:
        raise RuntimeError(f"Page subtitle does not fit: {subtitle}")


def source_note(page: pymupdf.Page, text: str) -> None:
    remaining = page.insert_textbox(
        (42, 780, 553, 802), text, fontname="helv", fontsize=7.1, color=MUTED
    )
    if remaining < 0:
        raise RuntimeError(f"Source note does not fit: {text}")


def card(page: pymupdf.Page, x: float, label: str, value: str, note: str) -> None:
    page.draw_rect((x, 244, x + 121, 324), color=None, fill=PALE)
    page.insert_text(
        (x + 10, 262), label.upper(), fontname="hebo", fontsize=7, color=MUTED
    )
    page.insert_text((x + 10, 290), value, fontname="hebo", fontsize=17, color=INK)
    page.insert_text((x + 10, 309), note, fontname="helv", fontsize=7.5, color=MUTED)


def architecture(page: pymupdf.Page) -> None:
    page.insert_text(
        (42, 358), "FROZEN PRICING RECIPE", fontname="hebo", fontsize=8, color=ACCENT
    )
    boxes = [
        ("Load economics", "Mileage curve, equipment,\nweight, weekday, coordinates"),
        ("Two transparent fits", "Market + lag OLS;\n45-day recency Huber"),
        ("Fixed blend", "0.50 OLS\n+ 0.50 Huber"),
        ("Rate prediction", "Positive dollars\nper load"),
    ]
    xs = [42, 172, 302, 432]
    for i, (label, detail) in enumerate(boxes):
        page.draw_rect(
            (xs[i], 378, xs[i] + 112, 456), color=RULE, fill=(1, 1, 1), width=0.8
        )
        page.insert_textbox(
            (xs[i] + 7, 389, xs[i] + 105, 407),
            label,
            fontname="hebo",
            fontsize=8.2,
            color=INK,
        )
        page.insert_textbox(
            (xs[i] + 7, 411, xs[i] + 105, 451),
            detail,
            fontname="helv",
            fontsize=7.5,
            color=MUTED,
            lineheight=1.2,
        )
        if i < len(xs) - 1:
            page.draw_line(
                (xs[i] + 114, 417), (xs[i + 1] - 4, 417), color=ACCENT, width=1.2
            )


def page_one(data: dict) -> None:
    page = _DOC.new_page(width=PAGE.width, height=PAGE.height)
    chrome(page, 1, "Executive summary")
    page.insert_text(
        (42, 83),
        "MODEL REVIEW  /  FINAL TECHNICAL SUBMISSION",
        fontname="hebo",
        fontsize=8,
        color=ACCENT,
    )
    page.insert_textbox(
        (42, 103, 553, 174),
        "Freight price prediction\nwith market and geography context",
        fontname="hebo",
        fontsize=27,
        color=INK,
        lineheight=1.05,
    )
    html_box(
        page,
        (42, 182, 553, 232),
        "The model estimates dollar rates for the supplied loads. Its frozen economic blend beat tested boosters in development, but September-October MAE rose to $139.69; the Huber component performed better. Hidden accuracy is unknown.",
        size=9.3,
    )
    dev = metric_row(data["phase3"], "economic_blend")
    hold = metric_row(data["phase4"], "economic_blend")
    card(page, 42, "Development MAE", money(dev.mae), "19,367 future-month rows")
    card(page, 171, "Internal holdout", money(hold.mae), "9,523 Sep-Oct loads")
    card(
        page,
        300,
        "Typical holdout MAE",
        money(hold.typical_mae),
        "RPM from $0.50 to $5",
    )
    card(page, 429, "Final predictions", "12,000", "all positive, finite")
    architecture(page)
    html_box(
        page,
        (42, 479, 553, 774),
        "<h2>What the evidence supports</h2>"
        "<p><b>Economic structure mattered.</b> A smooth mileage curve, equipment effects, weight handling, market terms and continuous geography generalized better in development than tested CatBoost and LightGBM configurations.</p>"
        "<p><b>Two risks remain unresolved.</b> Error increased on the later holdout, with strong underprediction. Final inputs contain eight cities absent from training, but September-October has no unseen-city examples.</p>"
        "<p><b>Inference is retrospective.</b> The model uses a same-day market median built from all unlabeled validation rows. This is a batch assumption, not an availability guarantee for a live quote.</p>"
        "<p class='note'>Development results are pooled May-August expanding-window predictions. Holdout results are September-October labels evaluated once after freezing. Neither measures hidden validation accuracy.</p>",
        size=10.1,
    )
    source_note(
        page,
        "Evidence: results/phase3/comparison.csv; results/phase4/holdout_metrics.csv; results/phase5/prediction_summary.json",
    )


def page_two(data: dict) -> None:
    page = _DOC.new_page(width=PAGE.width, height=PAGE.height)
    chrome(page, 2, "Price structure")
    title(
        page,
        "Price rises with miles; RPM falls",
        "The data support a curved pricing basis and equipment-specific rates, not a literal cost ledger.",
    )
    page.insert_image(
        (42, 151, 553, 390),
        filename=str(ROOT / "results/phase2/figures/price_distance.png"),
        keep_proportion=True,
    )
    page.insert_textbox(
        (42, 394, 553, 416),
        "Observed Jan-Aug medians by fixed mileage band and equipment. Both panels share the same shipment records.",
        fontname="helv",
        fontsize=7.5,
        color=MUTED,
    )
    left = (
        "<h2>The distance curve</h2>"
        "<p>Total price tracks mileage strongly: monthly Spearman correlations range from 0.974 to 0.979. RPM moves in the opposite direction (-0.772 to -0.740), so a constant price-per-mile rule misses the short-haul premium.</p>"
        "<p>A straight-line diagnostic with equipment effects overpredicts central short hauls by a median $106.01. Adding a square-root mileage basis reduced this group's median signed error from +$94.11 to -$13.78 and pooled diagnostic MAE from $120.60 to $111.50 across all four development folds.</p>"
        "<p>Positive fitted intercepts are compatible with dispatch or handling costs, but zero miles lie outside the observed 70-mile minimum. These observations cannot identify actual cost, surcharge or margin.</p>"
        "<h3>Decision</h3><p>Keep mileage curvature and equipment interactions. Treat coefficients as predictive structure, not causal cost estimates.</p>"
    )
    right = (
        "<h2>Shift and measurement</h2>"
        "<p>Jan-Aug versus Nov-Dec daily market index has Wasserstein distance 0.1955 and PSI 4.72; its median falls from 1.1200 to 0.9229. This is feature shift, not proof that market change caused the holdout error.</p>"
        "<p>Weight is missing more often in Nov-Dec (1.38% versus 0.61% in Jan-Aug). The pipeline retains missing and negative-weight flags and fits imputation within training data.</p>"
        "<p><b>quote_signal is excluded.</b> Its monthly correlation with RPM changes sign repeatedly: +0.447 in January, -0.472 in April, +0.477 in June, -0.468 in July, and near zero in August. Similar marginal distributions do not rescue an unstable conditional relationship.</p>"
        "<p class='note'>Extreme labels were retained. Of 317 observations above $5/mile across Jan-Oct, 250 occur in Jan-Aug and 67 in the later holdout. The threshold describes a tail; it does not establish corruption.</p>"
    )
    html_box(page, (42, 427, 290, 778), left, size=9.3)
    html_box(page, (306, 427, 553, 778), right, size=9.3)
    source_note(
        page,
        "Evidence: phase2/figures/price_distance.png; diagnostic_metrics.csv; diagnostic_distance_errors.csv; numeric_shift.csv; monthly_associations.csv; category_shift.csv",
    )


def page_three(data: dict) -> None:
    page = _DOC.new_page(width=PAGE.width, height=PAGE.height)
    chrome(page, 3, "Validation and selection")
    title(
        page,
        "Selection rewarded a compact economic blend",
        "All development comparisons use the same expanding-window dates and original dollar targets.",
    )
    page.insert_text(
        (42, 161), "TEMPORAL EVALUATION", fontname="hebo", fontsize=8, color=ACCENT
    )
    periods = [
        (42, "Jan-Apr", "predict May"),
        (172, "Jan-May", "predict June"),
        (302, "Jan-Jun", "predict July"),
        (432, "Jan-Jul", "predict August"),
    ]
    for i, (x, train, test) in enumerate(periods):
        page.draw_rect((x, 178, x + 112, 226), color=RULE, fill=PALE, width=0.6)
        page.insert_text((x + 8, 196), train, fontname="hebo", fontsize=9, color=INK)
        page.insert_text((x + 8, 213), test, fontname="helv", fontsize=8, color=MUTED)
        if i < 3:
            page.draw_line((x + 114, 201), (x + 126, 201), color=ACCENT, width=1)
    html_box(
        page,
        (42, 241, 553, 317),
        "<p>Preprocessing is fitted on each training prefix. The four forecast months contribute 19,367 pooled out-of-fold rows. September-October (9,523 rows) was held outside feature and model selection, then scored once after freezing. The final recipe was subsequently retrained on all 48,000 labeled Jan-Oct loads.</p>"
        "<p class='note'>Temporal validation tests future-month transfer. City-held-out stress tests were run separately.</p>",
        size=9.5,
    )
    p3 = data["phase3"]
    models = [
        ("economic_blend", "Economic blend"),
        ("economic_ols_market_lag_spatial", "Single economic OLS"),
        ("cat_rpm_mae_market", "CatBoost, RPM L1"),
        ("lgb_log_mae_market", "LightGBM, log-rate L1"),
        ("cat_residual_mae_market_recent_base", "Economic + CatBoost residual"),
    ]
    rows = "".join(
        f"<tr><td>{label}</td><td>{money(metric_row(p3, name).mae)}</td>"
        f"<td>{money(metric_row(p3, name).typical_mae)}</td>"
        f"<td>{money(metric_row(p3, name).rmse)}</td></tr>"
        for name, label in models
    )
    html_box(
        page,
        (42, 327, 553, 505),
        "<h2>Like-for-like development comparison</h2>"
        "<table><tr><th>Model</th><th>MAE</th><th>Typical MAE</th><th>RMSE</th></tr>"
        + rows
        + "</table><p class='note'>USD/load. Typical loads have observed RPM from $0.50 through $5; all original targets remain in the primary metrics.</p>",
        size=9.2,
    )
    html_box(
        page,
        (42, 524, 553, 778),
        "<h2>Why the blend stayed simple</h2>"
        "<p>The fixed 50/50 blend combines a standardized linear model with a daily market median, strictly prior seven-day market lag, mileage-scaled geographic curvature and weight/calendar effects, with a curved Huber regression using a 45-day recency half-life. Both components use the original rate target; no clipping or outlier deletion is applied.</p>"
        "<p>The blend improves development MAE over standalone economic OLS ($105.23 versus $105.99) and over the tested CatBoost and LightGBM configurations. Held-city development MAE is $112.85 across 8,957 rows, versus $116.67 for OLS. A more complex economic-residual CatBoost reaches $108.92, so it was not selected.</p>"
        "<p>Market-free boosting, direct-rate and RPM formulations, log-rate objectives, robust losses and residual correction were compared. The small fixed blend was chosen for repeated MAE and geographic evidence with two interpretable fits, not because every metric favored it.</p>",
        size=9.6,
    )
    source_note(
        page,
        "Evidence: results/phase3/frozen_candidate.json; comparison.csv; geographic_history_summary.csv; DECISIONS.md",
    )


def page_four(data: dict) -> None:
    page = _DOC.new_page(width=PAGE.width, height=PAGE.height)
    chrome(page, 4, "Holdout and errors")
    title(
        page,
        "The later holdout was materially harder",
        "Frozen September-October evaluation; no feature changes, tuning or reselection followed the label read.",
    )
    dev = metric_row(data["phase3"], "economic_blend")
    hold = metric_row(data["phase4"], "economic_blend")
    huber = metric_row(data["phase4"], "economic_huber_market_recent")
    metric_rows = (
        f"<tr><td>Development, May-Aug</td><td>19,367</td><td>{money(dev.mae)}</td><td>{money(dev.rmse)}</td><td>{money(dev.typical_mae)}</td><td>{money(dev.mean_signed_error)}</td></tr>"
        f"<tr><td>Internal holdout, Sep-Oct</td><td>{int(hold.rows):,}</td><td>{money(hold.mae)}</td><td>{money(hold.rmse)}</td><td>{money(hold.typical_mae)}</td><td>{money(hold.mean_signed_error)}</td></tr>"
    )
    html_box(
        page,
        (42, 151, 553, 255),
        "<table><tr><th>Period / frozen blend</th><th>Rows</th><th>MAE</th><th>RMSE</th><th>Typical MAE</th><th>Bias</th></tr>"
        + metric_rows
        + "</table><p class='note'>Signed bias is prediction minus target. Holdout median absolute error is $60.24; P90 and P95 are $200.54 and $273.87. A 5,000-draw seven-day circular block bootstrap gives blend MAE 95% interval $121.14-$159.61, describing this period rather than hidden-set performance.</p>",
        size=8.8,
    )
    boot = read_csv("results/phase4/bootstrap.csv")
    comp = boot.loc[
        (boot.block_days == 7)
        & (boot.comparison == "economic_huber_market_recent")
        & (boot.metric == "mae")
    ].iloc[0]
    html_box(
        page,
        (42, 266, 553, 330),
        f"<div class='callout'><b>Frozen-component comparison.</b> The Huber component scored {money(huber.mae)} MAE. Blend minus Huber is {money(comp.point)} (95% time-block interval {money(comp.ci_lower)} to {money(comp.ci_upper)}). Huber is better on this holdout; the preselected blend was retained and reported unchanged.</div>",
        size=9.4,
    )
    failures = [
        (
            "Broad underprediction",
            "8,535/9,523 targets exceed prediction; mean bias -$113.09. All 61 holdout days have negative mean error.",
        ),
        (
            "Exceptional-price tail",
            "67 loads above $5/mile: MAE $6,033, P95 error $13,690; 86.56% of squared error. 23 below $0.50/mile: MAE $1,893.",
        ),
        (
            "Long-haul dollars",
            "2,701 loads at >=1,500 miles: MAE $248.18, bias -$207.26, 64.51% of squared error.",
        ),
        (
            "Flatbed typical loads",
            "n=1,760; MAE $120.34 versus Dry Van $81.76 and Reefer $100.06.",
        ),
        (
            "Low market regime",
            "612 loads below training market minimum: MAE $173.25, bias -$161.87, P95 absolute error $349.79.",
        ),
    ]
    table_rows = "".join(
        f"<tr><td><b>{name}</b></td><td>{evidence}</td></tr>"
        for name, evidence in failures
    )
    html_box(
        page,
        (42, 342, 553, 710),
        "<h2>Where holdout errors concentrate</h2><table><tr><th>Failure mode</th><th>Evidence</th></tr>"
        + table_rows
        + "</table>",
        size=8.8,
    )
    page.insert_image(
        (42, 500, 553, 692),
        filename=str(ROOT / "results/phase6/holdout_daily_bias.png"),
        keep_proportion=True,
    )
    html_box(
        page,
        (42, 716, 553, 778),
        "<p>Rare tails and long moves dominate RMSE and dollar exposure; typical-load errors are smaller. These are reasons to monitor uncertainty and investigate missing service context, not to delete valid targets or adjust frozen predictions.</p>",
        size=9,
    )
    source_note(
        page,
        "Evidence: results/phase4/holdout_metrics.csv; segments.csv; bootstrap.csv; failure_register.csv",
    )


def page_five(data: dict) -> None:
    page = _DOC.new_page(width=PAGE.width, height=PAGE.height)
    chrome(page, 5, "Geography + tails")
    title(
        page,
        "Geography and rare prices remain difficult",
        "The holdout answers temporal transfer for seen cities. It does not answer the final unseen-city question.",
    )
    final = data["final"]
    results = read_csv("results/phase475/experimental_results.csv")
    geo = results.loc[
        (results.experiment == "joint_city_temporal") & (results.metric == "mae_delta")
    ]
    may = geo.loc[geo.cohort.str.startswith("through_apr_predict_may_jun")].iloc[0]
    jul = geo.loc[geo.cohort.str.startswith("through_jun_predict_jul_aug")].iloc[0]
    left = (
        "<h2>Geographic transfer</h2>"
        f"<p>The final inputs include {final['unseen_city_loads']:,} loads involving {len(final['unseen_cities'])} cities absent from training; {final['out_of_hull_endpoint_count']} of 24,000 endpoints lie outside the Jan-Aug coordinate hull. The internal holdout has no unseen-city loads.</p>"
        f"<p>A separate, previously used eight-city stress cohort combined city exclusion with future months. Held-city MAE rose {money(may.value)} on {int(may.n):,} May-June rows (95% date-block interval +$0.74 to +$2.27) and {money(jul.value)} on {int(jul.n):,} July-August rows (interval -$0.46 to +$0.59). These cities are not the final unseen-city set; this reused development evidence is not an independent generalization guarantee.</p>"
        "<p>Adjusted reverse-lane residual gaps had median absolute size $0.028/mile; only 57.4% of 564 supported pairs kept the same sign across time halves. Continuous coordinates avoid city-name memorization, but outside-hull locations remain extrapolations. Final-city error is unknown.</p>"
    )
    events = results.loc[results.experiment == "exceptional_event_classifier"]
    may_ap = events.loc[
        (events.cohort == "2025-05") & (events.metric == "average_precision")
    ].iloc[0]
    may_prevalence = events.loc[
        (events.cohort == "2025-05") & (events.metric == "prevalence")
    ].iloc[0]
    aug_ap = events.loc[
        (events.cohort == "2025-08") & (events.metric == "average_precision")
    ].iloc[0]
    aug_prevalence = events.loc[
        (events.cohort == "2025-08") & (events.metric == "prevalence")
    ].iloc[0]
    right = (
        "<h2>Predictability audit</h2>"
        f"<p>Events occur in 0.8%-1.0% of monthly loads. Average precision was {may_ap.value:.2%} versus {may_prevalence.value:.2%} prevalence in May, and {aug_ap.value:.2%} versus {aug_prevalence.value:.2%} in August. Model-versus-distance intervals include zero in all four months.</p>"
        "<p>Peer matching covered 163/250 high-price and 48/80 low-price events with at least three comparables. Median scaled MAD was 0.055/0.051 RPM respectively. The labels are unusual relative to ordinary nearby freight, but service and contract context is unobserved.</p>"
        "<p>No dependable alert is demonstrated. Quote outcome, commodity, accessorials, appointment urgency, carrier capacity and market publication time are plausible high-value additions.</p>"
    )
    html_box(page, (42, 151, 290, 385), left, size=8.9)
    html_box(page, (306, 151, 553, 398), right, size=8.7)
    page.insert_image(
        (42, 408, 553, 692),
        filename=str(ROOT / "results/phase475/historical_horizon_error.png"),
        keep_proportion=True,
    )
    html_box(
        page,
        (42, 701, 553, 778),
        "<p><b>Historical replay, not an independent test.</b> Training through April gave May-June MAE $111.17, but later-block MAE rose from $90.22 to $131.17. Training through June gave July-August MAE $103.08; later-block MAE was $106.79 versus $99.23 in days 1-30. Market context was fixed from each complete unlabeled window.</p>",
        size=8.7,
    )
    source_note(
        page,
        "Evidence: results/phase2/summary.json; results/phase5/prediction_summary.json; results/phase475/experimental_results.csv; DEPLOYMENT_AUDIT.md",
    )


def page_six(data: dict) -> None:
    page = _DOC.new_page(width=PAGE.width, height=PAGE.height)
    chrome(page, 6, "Reproduction")
    title(
        page,
        "December chart and reproducibility",
        "The fixed Lexington-to-Fort Wayne scenario uses the official scorer's chart output.",
    )
    final = data["final"]
    december = final["december_rate_summary"]
    page.insert_image(
        (42, 152, 553, 319),
        filename=str(ROOT / "scorer_results/candidate_december.png"),
        keep_proportion=True,
    )
    page.insert_textbox(
        (42, 322, 553, 341),
        f"31 daily predictions; median {money(december['median'])}, range {money(december['min'])} to {money(december['max'])}. Fixed 360 miles, Dry Van, 32,000 lb.",
        fontname="helv",
        fontsize=8.3,
        color=MUTED,
    )
    html_box(
        page,
        (42, 350, 553, 437),
        "<div class='callout'><b>Feature-availability contract.</b> The complete 12,000-row unlabeled validation batch supplies a same-day market median on each of its 61 dates. The same immutable context feeds validation and December chart predictions; the seven-day lag uses strictly earlier dates. The chart-only CSV does not contain market data. This retrospective assessment assumption is not valid for a prospective quote before same-day publication, and incomplete batches can shift predictions materially.</div>",
        size=9,
    )
    html_box(
        page,
        (42, 450, 553, 545),
        "<h2>Reproduce the frozen outputs</h2><p><code>source phase-env.sh<br>python -W error::RuntimeWarning -m src.generate_predictions<br>python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv</code></p><p class='note'>The scorer checks output contracts and draws the fixed December series. It does not measure hidden validation accuracy.</p>",
        size=9,
    )
    validation_hash = final["prediction_files"]["validation_predictions.csv"]
    chart_hash = final["prediction_files"]["december_chart_inputs.csv"]
    html_box(
        page,
        (42, 555, 553, 670),
        "<h2>Verified deliverables</h2><table><tr><th>Output</th><th>Rows</th><th>SHA-256</th></tr>"
        f"<tr><td>validation_predictions.csv</td><td>12,000</td><td><code>{validation_hash[:16]}...</code></td></tr>"
        f"<tr><td>december_chart_inputs.csv</td><td>31</td><td><code>{chart_hash[:16]}...</code></td></tr></table>"
        "<p class='note'>Full hashes and aggregate prediction distributions: results/phase5/prediction_summary.json. Original inputs and score.py remain checksum-verified.</p>",
        size=8.7,
    )
    html_box(
        page,
        (42, 675, 553, 778),
        "<h2>Limits to carry into review</h2><p>Hidden validation targets are unavailable; final hidden accuracy is unknown. September-October evidence is one time block, with all-day underprediction and tail-dominated RMSE. The model has no labeled examples for the eight final unseen cities. Same-day market availability is not promised by the assessment. A separate 2-3 minute Loom and an approved public repository are still required assessment handoff steps.</p>",
        size=8.8,
    )
    source_note(
        page,
        "Evidence: official assessment PDF; results/phase4/batch_consistency.csv; results/phase5/prediction_summary.json",
    )


def build_report() -> Path:
    global _DOC
    data = verify_sources()
    build_holdout_daily_figure()
    build_holdout_mae_svg()
    _DOC = pymupdf.open()
    for builder in (page_one, page_two, page_three, page_four, page_five, page_six):
        builder(data)
    _DOC.set_metadata(
        {
            "title": "Spotter Freight Rate Prediction - Technical Submission",
            "author": "Machine Learning Engineering Assessment",
            "subject": "Frozen model, temporal validation, failure analysis, fixed December chart",
            "keywords": "freight pricing, temporal validation, economic regression",
        }
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    _DOC.save(OUTPUT, garbage=4, deflate=True)
    _DOC.close()
    verify_pdf()
    verify_readme()
    verify_readme_visuals()
    return OUTPUT


def verify_pdf() -> None:
    if not OUTPUT.is_file():
        raise FileNotFoundError(OUTPUT)
    doc = pymupdf.open(OUTPUT)
    if len(doc) != 6:
        raise ValueError(f"Expected six pages, found {len(doc)}")
    text = "\n".join(page.get_text() for page in doc)
    required = (
        "Freight price prediction",
        "The distance curve",
        "TEMPORAL EVALUATION",
        "September-October",
        "Geographic transfer",
        "December chart and reproducibility",
        "market median",
    )
    missing = [
        phrase for phrase in required if phrase.casefold() not in text.casefold()
    ]
    if missing:
        raise ValueError(f"Report is missing expected text: {missing}")
    for number, page in enumerate(doc, start=1):
        if number in (2, 4, 5, 6) and not page.get_images():
            raise ValueError(f"Page {number} has no visual exhibit")
        if "SPOTTER  /  FREIGHT RATE PREDICTION" not in page.get_text():
            raise ValueError(f"Page {number} is missing its running header")
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.2, 1.2), alpha=False)
        if pix.width < 700 or pix.height < 900:
            raise ValueError(f"Page {number} did not render at review resolution")
    doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate source artifacts and existing PDF",
    )
    args = parser.parse_args()
    verify_sources()
    if args.check:
        verify_readme()
        verify_pdf()
        verify_readme_visuals()
        print(f"Report verified: {OUTPUT.relative_to(ROOT)} (6 pages)")
    else:
        report = build_report()
        print(f"Built and verified: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
