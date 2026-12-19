"""Publication figures drawn directly from the saved statistical tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from scipy.spatial import ConvexHull

INK = "#19323D"
TEAL = "#167D78"
GOLD = "#B9682B"
SLATE = "#647985"
GRID = "#DCE3E4"
EQUIPMENT_COLORS = {"Dry Van": INK, "Flatbed": GOLD, "Reefer": TEAL}

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRID,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "savefig.facecolor": "white",
}


def title(fig, headline, subtitle):
    fig.text(0.055, 0.96, headline, fontsize=17, weight="bold", va="top")
    fig.text(0.055, 0.895, subtitle, fontsize=10, color=SLATE, va="top")


def distance_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.1))
    title(
        fig,
        "Longer trips cost more, but short trips cost more per mile",
        "Jan–Aug 2025 · median observed rate within fixed mileage bands",
    )
    for equipment, color in EQUIPMENT_COLORS.items():
        group = table.loc[table.equipment.eq(equipment)].sort_values("distance_median")
        for ax, metric in zip(axes, ("rate_median", "rpm_median")):
            ax.plot(
                group.distance_median,
                group[metric],
                marker="o",
                ms=4,
                lw=2,
                color=color,
                label=equipment,
            )
    for ax, xlabel, ylabel in zip(
        axes,
        ["Distance (miles)"] * 2,
        ["Median freight price ($)", "Median price ($/mile)"],
    ):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y")
    axes[0].legend(loc="upper left")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.79, bottom=0.15, wspace=0.30)
    return fig


def stability_figure(associations, market):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.5))
    title(
        fig,
        "Quote reliability changes regime; the market level also shifts",
        "Target associations stop in August · later months contain feature-only market summaries",
    )
    quote = axes[0]
    x = np.arange(len(associations))
    quote.axhline(0, color=SLATE, lw=0.9)
    quote.plot(
        x,
        associations.quote_rpm_pearson,
        color=INK,
        marker="o",
        lw=2,
        label="All labeled rates",
    )
    quote.plot(
        x,
        associations.quote_rpm_pearson_le5,
        color=GOLD,
        marker="o",
        lw=1.8,
        linestyle="--",
        label="RPM ≤ $5 (diagnostic)",
    )
    quote.set(
        xticks=x,
        xticklabels=[month[5:] for month in associations.month],
        xlabel="Month of 2025",
        ylabel="Pearson r with rate per mile",
        ylim=(-1.05, 1.05),
    )
    quote.grid(axis="y")
    quote.legend(loc="lower left", fontsize=9)
    ax = axes[1]
    months = np.arange(len(market))
    ax.axvspan(7.5, 9.5, color=SLATE, alpha=0.09, label="Holdout features")
    ax.axvspan(9.5, 11.5, color=TEAL, alpha=0.09, label="Final features")
    ax.fill_between(
        months,
        market.market_q10,
        market.market_q90,
        color=TEAL,
        alpha=0.15,
        label="10th–90th percentile",
    )
    ax.plot(months, market.market_median, color=TEAL, marker="o", lw=2, label="Median")
    ax.set(
        xticks=months,
        xticklabels=[month[5:] for month in market.month],
        xlabel="Month of 2025",
        ylabel="Market index (unitless)",
        xlim=(-0.35, 11.5),
    )
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.79, bottom=0.15, wspace=0.30)
    return fig


def tail_figure(by_distance, errors):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    title(
        fig,
        "Rare pricing tails have an outsized effect on squared error",
        "Jan–Aug high-RPM prevalence · May–Aug out-of-time residuals from the geographic market Huber diagnostic",
    )
    ax = axes[0]
    x = np.arange(len(by_distance))
    bars = ax.bar(x, by_distance.high_pct, color=TEAL, width=0.66)
    ax.bar_label(
        bars,
        labels=[f"{int(n)}" for n in by_distance.high_rows],
        padding=3,
        color=SLATE,
        fontsize=9,
    )
    ax.set(
        xticks=x,
        xticklabels=by_distance.distance_band,
        xlabel="Distance band (miles)",
        ylabel="Loads above $5/mile (%)",
    )
    ax.tick_params(axis="x", labelrotation=30)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    ax.set_ylim(0, by_distance.high_pct.max() * 1.23)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.text(
        0.98,
        0.96,
        "Numbers show load counts",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=SLATE,
        fontsize=9,
    )
    comparison = errors.set_index("tail").loc[["high_gt5", "low_lt0p5"]]
    x = np.arange(3)
    metrics = ["row_pct", "absolute_error_pct", "squared_error_pct"]
    for offset, (label, row), color in zip(
        (-0.19, 0.19), comparison.iterrows(), (GOLD, INK)
    ):
        bars = axes[1].bar(
            x + offset,
            row[metrics].astype(float),
            width=0.35,
            color=color,
            label={"high_gt5": "RPM > $5", "low_lt0p5": "RPM < $0.50"}[label],
        )
        axes[1].bar_label(bars, fmt="%.1f%%", fontsize=9, padding=3)
    axes[1].set(
        xticks=x,
        xticklabels=["Loads", "Absolute error", "Squared error"],
        ylabel="Share of total (%)",
    )
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)
    axes[1].legend(loc="upper left")
    axes[1].set_ylim(0, comparison[metrics].max().max() * 1.20)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.22, wspace=0.27)
    return fig


def geography_figure(known, unseen):
    fig, axes = plt.subplots(
        1, 2, figsize=(11.6, 5.8), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    title(
        fig,
        f"{int(unseen.inside_coordinate_hull.sum())} of {len(unseen)} new cities fall within the known coordinate footprint",
        "Supplied coordinates, Jan–Aug city coverage and Nov–Dec unseen cities · distances are straight-line miles",
    )
    ax = axes[0]
    points = known[["lon", "lat"]].to_numpy()
    vertices = ConvexHull(points).vertices
    boundary = points[np.r_[vertices, vertices[0]]]
    ax.plot(
        boundary[:, 0], boundary[:, 1], color=GRID, lw=1.2, linestyle="--", zorder=0
    )
    ax.scatter(
        known.lon,
        known.lat,
        s=18,
        color=SLATE,
        alpha=0.65,
        label=f"Known city ({len(known)})",
    )
    for row in unseen.itertuples():
        ax.plot(
            [row.lon, row.nearest_lon],
            [row.lat, row.nearest_lat],
            color=GOLD,
            alpha=0.8,
            lw=1.3,
        )
    ax.scatter(
        unseen.lon,
        unseen.lat,
        s=52,
        color=GOLD,
        marker="D",
        edgecolor="white",
        linewidth=0.6,
        label=f"New city ({len(unseen)})",
        zorder=4,
    )
    ax.set(xlabel="Longitude (degrees)", ylabel="Latitude (degrees)")
    ax.set_aspect(1 / np.cos(np.radians(known.lat.mean())))
    ax.grid(alpha=0.6)
    ax.legend(loc="upper left", fontsize=9)
    ax = axes[1]
    ordered = unseen.sort_values("nearest_miles", ascending=True)
    labels = [f"{a} → {b}" for a, b in zip(ordered.city, ordered.nearest_city)]
    bars = ax.barh(labels, ordered.nearest_miles, color=GOLD, height=0.6)
    ax.bar_label(
        bars,
        labels=[f"{value:.1f}" for value in ordered.nearest_miles],
        padding=4,
        fontsize=9,
    )
    ax.set(
        xlabel="Distance to nearest known city (miles)",
        xlim=(0, ordered.nearest_miles.max() * 1.25),
    )
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.14, wspace=0.66)
    return fig


def experiment_figure(scores):
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    title(
        fig,
        "Pricing formulations are compared across future months",
        "Each point is raw-dollar MAE on a May–Aug future-month fold; all fits use earlier months",
    )
    styles = {
        "equipment_rpm": ("Equipment median RPM", SLATE, "--"),
        "fixed_distance_huber": ("Fixed + mileage Huber", GOLD, "--"),
        "curve_geo_date_huber": ("Curved economic, no market", "#7967A1", "-"),
        "curve_geo_market_huber": ("Curved economic + daily market", TEAL, "-"),
        "geo_market_tree": ("Shallow histogram boosting", INK, "-"),
        "curve_geo_market_ols": ("Curved economic OLS + market", "#305C90", "--"),
    }
    for name, (label, color, linestyle) in styles.items():
        group = scores[(scores.model.eq(name)) & scores.fold.ne("pooled")].sort_values(
            "fold"
        )
        ax.plot(
            [month[5:] for month in group.fold],
            group.mae,
            color=color,
            linestyle=linestyle,
            label=label,
            marker="o",
            lw=2,
            ms=5,
        )
    ax.set(xlabel="Evaluation month of 2025", ylabel="Mean absolute error ($)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=9)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.79, bottom=0.29)
    return fig


def render_figures(tables, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = {
            "price_distance": distance_figure(tables["distance_economics"]),
            "feature_stability": stability_figure(
                tables["monthly_associations"], tables["monthly_market"]
            ),
            "pricing_tails": tail_figure(
                tables["tail_by_distance"], tables["tail_oof_errors"]
            ),
            "geographic_coverage": geography_figure(
                tables["known_city_coordinates"], tables["unseen_cities"]
            ),
            "forward_diagnostics": experiment_figure(tables["diagnostic_metrics"]),
        }
        for name, figure in figures.items():
            figure.savefig(directory / f"{name}.png", dpi=220)
            plt.close(figure)
