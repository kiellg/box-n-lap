"""Create Box N' Lap figures and summary statistics from the training split."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

if __package__:
    from .preprocess import ROOT, SPLIT_YEARS, pace_summary, write_summary
else:
    from preprocess import ROOT, SPLIT_YEARS, pace_summary, write_summary


COMPOUND_COLORS = {
    "SOFT": "#C74440", "MEDIUM": "#AD771A", "HARD": "#687A91",
    "INTERMEDIATE": "#288175", "WET": "#3E6AAB", "Unreported": "#777777",
}
TRAINING_COLORS = ("#526A93", "#228079")
PACE_COLOR = "#176D65"
CIRCUITS = ("Bahrain Grand Prix", "British Grand Prix", "Hungarian Grand Prix")
EXAMPLE = (2023, "Bahrain Grand Prix", "VER")
MIN_AGE_GROUP = 10


def load_training_laps(path):
    laps = pd.read_parquet(path, engine="pyarrow")
    years = set(laps["Year"].unique())
    if years != set(SPLIT_YEARS["train"]) or laps["Year"].isna().any():
        raise ValueError("EDA requires a train.parquet containing only 2022 and 2023")
    return laps


def lap_records_figure(event_counts):
    counts = event_counts.sort_index(ascending=False)
    fig, (season_ax, event_ax) = plt.subplots(
        1, 2, figsize=(10.5, 8.1), width_ratios=(1, 3.5), layout="constrained",
    )
    fig.suptitle("Training lap records by season and event")
    seasons = [str(year) for year in counts.columns]
    bars = season_ax.bar(seasons, counts.sum(), color=TRAINING_COLORS, width=0.62)
    season_ax.bar_label(bars, labels=[f"{n:,}" for n in counts.sum()], padding=4)
    season_ax.set(title="Season totals", ylabel="Lap records", ylim=(0, counts.sum().max() * 1.12))
    season_ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    y = np.arange(len(counts))
    for offset, year, color in zip((-0.18, 0.18), counts.columns, TRAINING_COLORS):
        event_ax.barh(y + offset, counts[year], height=0.35, color=color, label=str(year))
    event_ax.set_yticks(y, [event.removesuffix(" Grand Prix") for event in counts.index])
    event_ax.set(title="Event coverage", xlabel="Lap records")
    event_ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    event_ax.legend(loc="lower right")
    return fig


def lap_time_figure(before, after, low, high):
    bins = np.linspace(low, high, 56)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10.5, 4.2), layout="constrained")
    fig.suptitle("Lap times before and after clean-pace eligibility")
    labels = ("All positive timed laps", "Clean-pace laps")
    for ax, values, label, color in zip(axes, (before, after), labels, (TRAINING_COLORS[0], PACE_COLOR)):
        counts, _ = np.histogram(values, bins)
        ax.stairs(counts / len(values), bins, fill=True, color=color, alpha=0.85)
        ax.set(title=f"{label} ({len(values):,})", xlabel="Lap time (s)", xlim=(low, high))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.text(0.98, 0.92, f"{len(values) - counts.sum():,} outside view", ha="right", transform=ax.transAxes)
    axes[0].set_ylabel("Share of laps per bin")
    return fig


def compounds_figure(counts):
    counts = counts.sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    bars = ax.barh(counts.index, counts, color=[COMPOUND_COLORS.get(compound, "#777777") for compound in counts.index])
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=5)
    ax.set(title="Tyre compounds on training laps", xlabel="Lap records", xlim=(0, counts.max() * 1.18))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return fig


def tyre_age_figure(clean):
    fig, axes = plt.subplots(1, len(CIRCUITS), figsize=(12.4, 4.35), layout="constrained")
    fig.suptitle(f"Median clean lap time by tyre age and circuit (at least {MIN_AGE_GROUP} laps per point)")
    plotted_groups = {}
    legend = {}
    for ax, circuit in zip(axes, CIRCUITS):
        lap_times = clean.loc[clean["EventName"].eq(circuit)]
        by_age = lap_times.groupby(["Compound", "TyreLife"])["LapTime"].agg(laps="count", median="median").reset_index()
        by_age = by_age.loc[by_age["laps"].ge(MIN_AGE_GROUP)]
        for compound, points in by_age.groupby("Compound"):
            marker = ax.scatter(points["TyreLife"], points["median"], s=18, color=COMPOUND_COLORS[compound])
            legend.setdefault(compound, marker)
        ax.set(title=circuit.removesuffix(" Grand Prix"), xlabel="Tyre age (laps)")
        plotted_groups[circuit] = {compound: len(points) for compound, points in by_age.groupby("Compound")}
    axes[0].set_ylabel("Median lap time (s)")
    if legend:
        fig.legend(legend.values(), legend.keys(), loc="outside lower center", ncol=len(legend))
    return fig, plotted_groups


def driver_figure(laps):
    year, event, driver = EXAMPLE
    example = laps.loc[laps["Year"].eq(year) & laps["EventName"].eq(event) & laps["Driver"].eq(driver)]
    if example.empty:
        raise ValueError(f"Missing EDA example driver {driver} at {year} {event}")
    times = example["LapTime"].where(example["ValidLapTime"])
    fig, ax = plt.subplots(figsize=(10.4, 4.7), layout="constrained")
    ax.plot(example["LapNumber"], times, color="#9AA2AB", lw=1.2, zorder=1)
    compounds = example["Compound"].fillna("Unreported")
    for compound, rows in example.groupby(compounds):
        ax.scatter(rows["LapNumber"], times.loc[rows.index], color=COMPOUND_COLORS.get(compound, "#777777"),
                   s=24, label=compound, zorder=3)
    for flag, label, style, color in (("PitInLap", "Pit in", "--", "#374054"), ("PitOutLap", "Pit out", ":", "#374054")):
        for index, lap in enumerate(example.loc[example[flag], "LapNumber"]):
            ax.axvline(lap, color=color, ls=style, lw=1.15, label=label if index == 0 else None)
    ax.set(title=f"{driver} lap progression at the {year} {event}", xlabel="Race lap", ylabel="Lap time (s)",
           xlim=(0.5, example["LapNumber"].max() + 0.5))
    fig.legend(*ax.get_legend_handles_labels(), ncol=4, loc="outside lower center")
    return fig, {"year": year, "event": event, "driver": driver, "lap_records": len(example),
                 "pit_in_laps": example.loc[example["PitInLap"], "LapNumber"].tolist(),
                 "pit_out_laps": example.loc[example["PitOutLap"], "LapNumber"].tolist()}


def quality_figure(laps, missing, reasons):
    columns = ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time", "Compound", "TyreLife", "Stint", "Position"]
    labels = ["Invalid lap time", "Inaccurate timing", "Other track status", "Pit in", "Pit out",
              "Opening lap", "Non-dry or missing compound", "Incomplete tyre information"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), layout="constrained")
    fig.suptitle(f"Pace data quality in {len(laps):,} training lap records")
    missing_counts = [missing[column] for column in columns]
    for ax, names, counts, title, color in (
        (axes[0], columns, missing_counts, "Missing lap and tyre fields", TRAINING_COLORS[0]),
        (axes[1], labels, list(reasons.values()), "Clean-pace exclusions (overlapping)", PACE_COLOR),
    ):
        fraction = np.array(counts) / len(laps)
        bars = ax.barh(names, fraction, color=color, height=0.65)
        ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4, fontsize=9)
        ax.set(title=title, xlabel="Share of training lap records", xlim=(0, fraction.max() * 1.30 + 0.005))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.invert_yaxis()
    return fig


def time_statistics(values):
    return {"count": len(values), "mean": float(values.mean()),
            "standard_deviation": float(values.std()), "minimum": float(values.min()),
            "median": float(values.median()), "p95": float(values.quantile(0.95)), "maximum": float(values.max())}


def create_outputs(laps, figure_dir, results_dir):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "figure.titlesize": 15, "figure.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#D9E0E7", "grid.linewidth": 0.65, "legend.frameon": False,
    })
    clean = laps.loc[laps["CleanPaceEligible"]]
    before = laps.loc[laps["ValidLapTime"], "LapTime"]
    after = clean["LapTime"]
    if after.empty:
        raise ValueError("Training split contains no eligible clean-pace laps")
    event_counts = laps.groupby(["EventName", "Year"]).size().unstack(fill_value=0)
    compounds = laps["Compound"].fillna("Unreported").value_counts()
    missing = laps.isna().sum().to_dict()
    summary = pace_summary(laps)
    low, high = before.quantile([0.005, 0.995]).tolist()
    age_figure, age_groups = tyre_age_figure(clean)
    example_figure, example = driver_figure(laps)
    figures = {
        "lap_records_by_season_event": lap_records_figure(event_counts),
        "lap_time_distributions": lap_time_figure(before, after, low, high),
        "tyre_compounds": compounds_figure(compounds),
        "tyre_age_vs_lap_pace": age_figure,
        "driver_lap_progression": example_figure,
        "missingness_and_filtering": quality_figure(laps, missing, summary["filter_reasons_overlapping"]),
    }
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=figure_dir) as staging_dir:
        for name, figure in figures.items():
            figure.savefig(Path(staging_dir) / f"{name}.png", dpi=300)
            plt.close(figure)
        for name in figures:
            filename = f"{name}.png"
            (Path(staging_dir) / filename).replace(figure_dir / filename)

    summary.update({
        "years": SPLIT_YEARS["train"],
        "records_per_season": laps.groupby("Year").size().to_dict(),
        "records_per_event": event_counts.to_dict(),
        "lap_time_seconds": {"all_positive": time_statistics(before), "clean_pace": time_statistics(after)},
        "lap_time_plot_limits_seconds": [low, high],
        "tyre_compound_counts": compounds.to_dict(),
        "tyre_age_plotted_groups": age_groups,
        "tyre_age_minimum_laps_per_group": MIN_AGE_GROUP,
        "example_driver": example,
        "missing_values": missing,
        "figures": [f"{name}.png" for name in figures],
    })
    write_summary(results_dir / "eda_summary.json", summary)
    return len(figures)


def main():
    try:
        laps = load_training_laps(ROOT / "data" / "processed" / "train.parquet")
        figure_dir = ROOT / "figures" / "eda"
        count = create_outputs(laps, figure_dir, ROOT / "results")
    except (OSError, ValueError) as error:
        raise SystemExit(f"EDA failed: {error}") from error
    print(f"Saved {count} training-only figures to {figure_dir}")


if __name__ == "__main__":
    main()
