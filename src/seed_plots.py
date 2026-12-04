"""Figures for the completed multi-seed validation study."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from .recurrent_plots import ARCH_COLORS, LABELS
from .training_artifacts import EXPERIMENTS, STUDY_SEEDS


SEED_MARKERS = {42: "o", 123: "s", 2026: "^"}
SEED_COLORS = {42: "#343C49", 123: "#5F4AA2", 2026: "#AE5C20"}


def mean_mae_figure(summary):
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    for position, row in enumerate(summary.itertuples(index=False)):
        ax.errorbar(position, row.mean_mae_seconds, yerr=row.std_mae_seconds, capsize=5,
                    color=ARCH_COLORS[row.architecture], fmt="o" if row.prediction_mode == "direct" else "D")
    ax.axhline(summary["persistence_mae_seconds"].iat[0], color="#343C49", ls="--", label="Persistence")
    ax.set_xticks(range(len(summary)), summary["configuration"].map(LABELS), rotation=20, ha="right")
    ax.set(title="Mean 2024 validation MAE and sample SD across seeds", ylabel="Validation MAE (s)")
    ax.legend()
    return fig


def seed_results_figure(seed_metrics, persistence_mae):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    names = list(ARCH_COLORS)
    positions = np.arange(len(names))
    for ax, mode in zip(axes, ("direct", "residual")):
        rows = seed_metrics.loc[seed_metrics["prediction_mode"].eq(mode)]
        for offset, seed in zip((-0.14, 0, 0.14), STUDY_SEEDS):
            values = rows.loc[rows["seed"].eq(seed)].set_index("architecture")["mae_seconds"].reindex(names)
            ax.scatter(positions + offset, values, marker=SEED_MARKERS[seed], color=SEED_COLORS[seed], label=str(seed))
        ax.axhline(persistence_mae, color="#777C86", ls="--", label="Persistence")
        ax.set_xticks(positions, [name.upper() for name in names])
        ax.set(title=mode.capitalize(), ylabel="Validation MAE (s)")
    fig.suptitle("Individual seed results by architecture")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    return fig


def prediction_mode_figure(seed_metrics, persistence_mae):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9.1, 4.5), layout="constrained")
    for ax, architecture in zip(axes, ARCH_COLORS):
        values = seed_metrics.loc[seed_metrics["architecture"].eq(architecture)].pivot(
            index="seed", columns="prediction_mode", values="mae_seconds",
        )
        for seed in STUDY_SEEDS:
            ax.plot([0, 1], values.loc[seed, ["direct", "residual"]], marker=SEED_MARKERS[seed],
                    color=SEED_COLORS[seed], label=str(seed), lw=1.25)
        ax.axhline(persistence_mae, color="#777C86", ls="--", label="Persistence")
        ax.set_xticks([0, 1], ["Direct", "Residual"])
        ax.set_title(architecture.upper())
    axes[0].set_ylabel("Validation MAE (s)")
    fig.suptitle("Direct and residual predictions paired by seed")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    return fig


def bootstrap_figure(bootstrap):
    fig, ax = plt.subplots(figsize=(7.7, 3.8), layout="constrained")
    positions = np.arange(len(bootstrap))
    colors = bootstrap["architecture"].map(ARCH_COLORS)
    ax.hlines(positions, bootstrap["ci95_lower_seconds"], bootstrap["ci95_upper_seconds"], color=colors, lw=2)
    ax.scatter(bootstrap["mean_mae_difference_seconds"], positions, color=colors, zorder=3)
    ax.axvline(0, color="#343C49", ls="--", lw=1)
    ax.set_yticks(positions, bootstrap["configuration"].map(LABELS))
    ax.invert_yaxis()
    ax.set(title="Mean paired MAE difference and 95% race bootstrap interval",
           xlabel="Model MAE minus persistence MAE (s)")
    return fig


def race_figure(races):
    values = races.pivot(index="EventName", columns="configuration", values="mae_seconds")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 8.5), layout="constrained")
    for ax, mode in zip(axes, ("direct", "residual")):
        cases = [case for case, (_, kind) in EXPERIMENTS.items() if kind == mode]
        differences = values[cases].subtract(values["persistence"], axis=0)
        bound = max(np.abs(differences.to_numpy()).max(), 1e-9)
        image = ax.imshow(differences, aspect="auto", cmap="RdBu_r",
                          norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
        ax.set_xticks(range(len(cases)), [EXPERIMENTS[key][0].upper() for key in cases])
        ax.set_yticks(range(len(values)), values.index.str.removesuffix(" Grand Prix"))
        ax.set_title(mode.capitalize())
        ax.grid(False)
        fig.colorbar(image, ax=ax, location="bottom", label="Model MAE minus persistence (s)")
    fig.suptitle("Seed-averaged MAE by 2024 Grand Prix")
    return fig


def parameter_figure(summary):
    fig, ax = plt.subplots(figsize=(7.9, 4.6), layout="constrained")
    for mode, marker in (("direct", "o"), ("residual", "D")):
        rows = summary.loc[summary["prediction_mode"].eq(mode)]
        ax.scatter(rows["parameter_count"], rows["mean_mae_seconds"], c=rows["architecture"].map(ARCH_COLORS),
                   marker=marker, label=mode.capitalize(), s=50, zorder=3)
    for architecture, group in summary.groupby("architecture"):
        ax.annotate(architecture.upper(), (group["parameter_count"].iat[0], group["mean_mae_seconds"].max()),
                    xytext=(0, 9), textcoords="offset points", ha="center")
    ax.axhline(summary["persistence_mae_seconds"].iat[0], color="#777C86", ls="--", label="Persistence")
    ax.margins(x=0.15, y=0.2)
    ax.set(title="Seed-averaged validation accuracy and parameter count",
           xlabel="Trainable parameters", ylabel="Mean validation MAE (s)")
    ax.legend()
    return fig


def make_figures(directory, seed_metrics, summary, bootstrap, by_race):
    persistence = summary["persistence_mae_seconds"].iat[0]
    plots = {
        "mean_mae_seed_sd": partial(mean_mae_figure, summary),
        "individual_seeds": partial(seed_results_figure, seed_metrics, persistence),
        "direct_vs_residual": partial(prediction_mode_figure, seed_metrics, persistence),
        "paired_mae_bootstrap": partial(bootstrap_figure, bootstrap),
        "mae_by_grand_prix": partial(race_figure, by_race),
        "mae_vs_parameters": partial(parameter_figure, summary),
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
