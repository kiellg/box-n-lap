"""Figures produced only by the authorized held-out evaluation."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np

from .baseline import ACTUAL, MODELS, PREDICTED
from .final_manifest import PRIMARY
from .recurrent_plots import ARCH_COLORS


def title_for(configuration):
    if configuration in MODELS:
        return MODELS[configuration]
    parts = configuration.split("_")
    features = "Lap-only" if parts[1] == "laponly" else f"Full {parts[2]}"
    return f"{parts[0].upper()} {features} {parts[-1].upper()}"


def comparison_figure(summary):
    rows = summary.sort_values("mean_mae_seconds", ascending=False)
    colors = ["#215C54" if name == PRIMARY else "#7A8CA6" for name in rows["configuration"]]
    fig, ax = plt.subplots(figsize=(8.4, 6.5), layout="constrained")
    bars = ax.barh(rows["configuration"].map(title_for), rows["mean_mae_seconds"], color=colors)
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(title="Held-out next-lap forecasting performance", xlabel="2025 MAE (s)",
           xlim=(0, rows["mean_mae_seconds"].max() * 1.2))
    return fig


def validation_figure(summary):
    rows = summary.sort_values("mean_mae_seconds", ascending=False)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.5, 6.3), layout="constrained")
    ax.hlines(y, rows["mean_validation_mae_seconds"], rows["mean_mae_seconds"], color="#B8BEC8")
    ax.scatter(rows["mean_validation_mae_seconds"], y, color="#34658D", label="2024 validation")
    ax.scatter(rows["mean_mae_seconds"], y, color="#A85821", marker="D", label="2025 test")
    ax.set_yticks(y, rows["configuration"].map(title_for))
    ax.set(title="Validation and held-out test MAE", xlabel="Mean MAE (s)")
    ax.legend()
    return fig


def architecture_figure(summary):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9.7, 4.0), layout="constrained")
    for ax, name, label in zip(axes, ("full_direct", "full_residual", "laponly"),
                               ("Full direct", "Full residual", "Lap-only residual")):
        selected = summary.set_index("configuration").loc[[f"{arch}_{name}_h64" for arch in ARCH_COLORS]]
        ax.bar([arch.upper() for arch in ARCH_COLORS], selected["mean_mae_seconds"], color=list(ARCH_COLORS.values()))
        ax.set_title(label)
    axes[0].set_ylabel("2025 MAE (s)")
    fig.suptitle("Architecture comparison at hidden size 64")
    return fig


def paired_design_figure(summary, variants, labels, title):
    fig, ax = plt.subplots(figsize=(7.1, 4.3), layout="constrained")
    rows = summary.set_index("configuration")
    for arch, color in ARCH_COLORS.items():
        values = rows.loc[[f"{arch}_{variant}_h64" for variant in variants], "mean_mae_seconds"]
        ax.plot([0, 1], values, marker="o", color=color, label=arch.upper())
    ax.set_xticks([0, 1], labels)
    ax.set(title=title, ylabel="2025 MAE (s)")
    ax.legend()
    return fig


def complexity_figure(summary):
    fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    models = summary.loc[summary["architecture"].ne("baseline")]
    markers = {"full_direct": "s", "full_residual": "o", "laponly": "D"}
    for variant, marker in markers.items():
        rows = models.loc[models["configuration"].str.contains("_" + variant + "_", regex=False)]
        ax.scatter(rows["parameter_count"], rows["mean_mae_seconds"], c=rows["architecture"].map(ARCH_COLORS),
                   marker=marker, s=55, label=variant.replace("_", " ").capitalize())
    ax.scatter([], [], c="#343C49", label="Color identifies architecture")
    for arch, color in ARCH_COLORS.items():
        ax.scatter([], [], color=color, label=arch.upper())
    ax.set(xscale="log", title="Held-out accuracy and trainable parameter count",
           xlabel="Trainable parameters (log scale)", ylabel="2025 MAE (s)")
    ax.legend(ncol=2, fontsize=8)
    return fig


def bootstrap_figure(pairs):
    rows = pairs.sort_values(["comparison_role", "mean_mae_difference_seconds"])
    y = np.arange(len(rows))
    colors = ["#215C54" if role == "primary" else "#7A8CA6" for role in rows["comparison_role"]]
    fig, ax = plt.subplots(figsize=(8.6, 6.1), layout="constrained")
    ax.hlines(y, rows["ci95_lower_seconds"], rows["ci95_upper_seconds"], color=colors, lw=2)
    ax.scatter(rows["mean_mae_difference_seconds"], y, color=colors, zorder=3)
    ax.axvline(0, color="#343C49", ls="--", lw=1)
    ax.set_yticks(y, [title_for(name) + (" (primary)" if role == "primary" else "")
                      for name, role in zip(rows["configuration"], rows["comparison_role"])])
    ax.invert_yaxis()
    ax.set(title="Paired MAE differences and 95% race bootstrap intervals",
           xlabel="Model MAE minus persistence MAE (s)")
    return fig


def race_figure(per_race, summary):
    matrix = per_race.pivot(index="EventName", columns="configuration", values="mae_seconds")
    matrix = matrix.reindex(columns=summary.sort_values("mean_mae_seconds")["configuration"])
    fig, ax = plt.subplots(figsize=(11.3, 8.8), layout="constrained")
    image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="cividis")
    ax.grid(False)
    ax.set_xticks(range(len(matrix.columns)), [title_for(case) for case in matrix], rotation=40, ha="right")
    ax.set_yticks(range(len(matrix)), matrix.index.str.removesuffix(" Grand Prix"))
    ax.set_title("2025 MAE by Grand Prix")
    fig.colorbar(image, ax=ax, label="MAE (s)", shrink=0.75)
    return fig


def progression_figure(predictions):
    baseline = predictions.loc[predictions["configuration"].eq("persistence")]
    coverage = baseline.groupby(["EventName", "Driver"], sort=True).size().sort_values(ascending=False, kind="stable")
    event, driver = coverage.index[0]
    rows = predictions.loc[predictions["EventName"].eq(event) & predictions["Driver"].eq(driver)]
    observed = baseline.loc[baseline["EventName"].eq(event) & baseline["Driver"].eq(driver)].set_index("LapNumber")
    laps = range(int(observed.index.min()), int(observed.index.max()) + 1)
    fig, ax = plt.subplots(figsize=(9.7, 4.6), layout="constrained")
    ax.plot(laps, observed[ACTUAL].reindex(laps), color="#20232B", lw=2, marker=".", label="Actual")
    ax.plot(laps, observed[PREDICTED].reindex(laps), color="#707681", ls="--", label="Persistence")
    for arch, color in ARCH_COLORS.items():
        selected = rows.loc[rows["configuration"].eq(f"{arch}_laponly_h64") & rows["seed"].eq(42)].set_index("LapNumber")
        ax.plot(laps, selected[PREDICTED].reindex(laps), color=color, lw=1.1, label=f"{arch.upper()} lap-only")
    ax.set(title=f"{driver} at the 2025 {event} (seed 42 models)", xlabel="Target race lap", ylabel="Lap time (s)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=8)
    return fig


def make_figures(directory, tables):
    summary = tables["configuration_summary"]
    plots = {
        "test_model_comparison": partial(comparison_figure, summary),
        "validation_vs_test": partial(validation_figure, summary),
        "architecture_comparison": partial(architecture_figure, summary),
        "direct_vs_residual": partial(paired_design_figure, summary, ("full_direct", "full_residual"),
                                    ("Direct", "Residual"), "Full-feature direct and residual forecasts at H64"),
        "full_vs_laponly": partial(paired_design_figure, summary, ("full_residual", "laponly"),
                                  ("Full", "Lap-only"), "Residual forecasts by feature set at H64"),
        "accuracy_vs_complexity": partial(complexity_figure, summary),
        "paired_race_bootstrap": partial(bootstrap_figure, tables["paired_race_bootstrap"]),
        "mae_by_grand_prix": partial(race_figure, tables["mae_by_grand_prix"], summary),
        "example_lap_progression": partial(progression_figure, tables["test_predictions"]),
    }
    settings = {"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                "axes.grid": True, "axes.axisbelow": True, "grid.color": "#DEE4EB", "legend.frameon": False}
    with plt.rc_context(settings):
        for name, plot in plots.items():
            figure = plot()
            try:
                figure.savefig(directory / f"{name}.png", dpi=300)
            finally:
                plt.close(figure)
