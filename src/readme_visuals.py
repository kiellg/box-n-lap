"""Generate Box n' Lap README figures from the saved aggregate evaluation."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "final_test"
OUTPUT = ROOT / "figures" / "readme"
MAE = "mean_mae_seconds"
DIFFERENCE = "mean_mae_difference_seconds"
PRIMARY_COLOR = "#157964"
BASELINE_COLOR = "#737373"
# Match the archived research plots without importing the training stack.
ARCH_COLORS = {"rnn": "#34658D", "lstm": PRIMARY_COLOR, "gru": "#AE5C20", "baseline": BASELINE_COLOR}
BASELINE_LABELS = {"persistence": "Persistence", "moving_average": "Moving average", "linear_regression": "Linear regression"}

STYLE = {
    "figure.facecolor": "white",
    "figure.constrained_layout.w_pad": 0.10,
    "axes.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "x",
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
}


def configuration_label(case):
    if case in BASELINE_LABELS:
        return BASELINE_LABELS[case]
    architecture, features, *mode, width = case.split("_")
    variant = "Lap-only residual" if features == "laponly" else f"Full {mode[0]}"
    return f"{architecture.upper()} {variant} {width.upper()}"


def label_rows(ax, configurations, primary):
    labels = [configuration_label(name) + (" (primary)" if name == primary else "")
              for name in configurations]
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    for tick, name in zip(ax.get_yticklabels(), configurations):
        if name == primary:
            tick.set_fontweight("bold")


def held_out_comparison(summary, primary):
    ordered = summary.sort_values(MAE)
    fig, ax = plt.subplots(figsize=(7.8, 5.2), layout="constrained")
    bars = ax.barh(range(len(ordered)), ordered[MAE], color=ordered["architecture"].map(ARCH_COLORS), height=0.64)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
    label_rows(ax, ordered.index, primary)
    ax.set(title="Held-out model comparison", xlabel="2025 mean absolute error (s)",
           xlim=(0, ordered[MAE].max() * 1.15))
    return fig


def relative_improvement(summary, primary):
    residual = summary.loc[summary["prediction_mode"].eq("residual")].sort_values(
        "mae_improvement_vs_persistence_pct", ascending=False)
    validation_mae = summary.at["persistence", "mean_validation_mae_seconds"]
    validation = 100 * (validation_mae - residual["mean_validation_mae_seconds"]) / validation_mae
    test = residual["mae_improvement_vs_persistence_pct"]
    positions = pd.RangeIndex(len(residual))
    colors = residual["architecture"].map(ARCH_COLORS)

    fig, ax = plt.subplots(figsize=(7.8, 3.9), layout="constrained")
    ax.axvline(0, color=BASELINE_COLOR, linestyle="--", linewidth=1)
    for position, before, after, color in zip(positions, validation, test, colors):
        ax.plot((before, after), (position - 0.11, position + 0.11), color=color, linewidth=1)
    ax.scatter(validation, positions - 0.11, facecolors="white", edgecolors=colors, zorder=3)
    ax.scatter(test, positions + 0.11, color=colors, marker="D", zorder=3)
    label_rows(ax, residual.index, primary)
    ax.set(title="Residual models across seasons", xlabel="MAE improvement over season-matched persistence (%)")
    handles = [
        Line2D([], [], marker="o", color=BASELINE_COLOR, markerfacecolor="white", linestyle="none",
               label="2024 validation"),
        Line2D([], [], marker="D", color=BASELINE_COLOR, linestyle="none", label="2025 held-out test"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=2)
    return fig


def paired_intervals(bootstrap, summary, primary):
    modes = bootstrap.index.map(summary["prediction_mode"])
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 6.0), layout="constrained", height_ratios=(7, 5))
    fig.suptitle("Paired differences against persistence (95% race-bootstrap intervals)")
    panels = (
        ("Residual models (detail scale)", bootstrap.loc[modes == "residual"]),
        ("Direct models and other baselines (wider scale)", bootstrap.loc[modes != "residual"]),
    )
    for ax, (title, cases) in zip(axes, panels):
        cases = cases.sort_values(DIFFERENCE)
        ax.axvline(0, color=BASELINE_COLOR, linestyle="--", linewidth=1)
        for index, (name, row) in enumerate(cases.iterrows()):
            lower, center, upper = row[["ci95_lower_seconds", DIFFERENCE, "ci95_upper_seconds"]]
            color = ARCH_COLORS[summary.at[name, "architecture"]]
            ax.errorbar(center, index, xerr=[[center - lower], [upper - center]],
                        fmt="o", color=color, capsize=3,
                        markerfacecolor="white" if lower <= 0 <= upper else color,
                        linewidth=2 if name == primary else 1.2)
        label_rows(ax, cases.index, primary)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Model MAE minus persistence MAE (s)")
    return fig


def main():
    summary = pd.read_csv(RESULTS / "configuration_summary.csv", index_col="configuration")
    bootstrap = pd.read_csv(RESULTS / "paired_race_bootstrap.csv", index_col="configuration")
    evaluation = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    primary = evaluation["primary_comparison"]["configuration"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = {
            "held_out_model_comparison": held_out_comparison(summary, primary),
            "relative_mae_improvement": relative_improvement(summary, primary),
            "paired_race_bootstrap": paired_intervals(bootstrap, summary, primary),
        }
        for name, figure in figures.items():
            figure.savefig(OUTPUT / f"{name}.png", dpi=300, metadata={"Title": f"Box n' Lap | {name.replace('_', ' ')}"})
            plt.close(figure)


if __name__ == "__main__":
    main()
