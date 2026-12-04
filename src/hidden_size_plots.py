"""Figures for the completed recurrent capacity study."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np

from .hidden_size_study import WIDTHS
from .recurrent_plots import ARCH_COLORS
from .seed_plots import SEED_COLORS, SEED_MARKERS
from .training_artifacts import STUDY_SEEDS


def width_axis(ax):
    ax.set(xticks=WIDTHS, xlabel="Hidden size")


def persistence_line(ax, persistence):
    ax.axhline(persistence, color="#343C49", ls="--", lw=1, label="Persistence")


def mean_figure(summary):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for offset, (architecture, color) in zip((-1.6, 0, 1.6), ARCH_COLORS.items()):
        rows = summary.loc[summary["architecture"].eq(architecture)].sort_values("hidden_size")
        ax.errorbar(rows["hidden_size"] + offset, rows["mean_mae_seconds"], yerr=rows["std_mae_seconds"],
                    color=color, marker="o", capsize=4, label=architecture.upper())
    persistence_line(ax, summary["persistence_mae_seconds"].iat[0])
    width_axis(ax)
    ax.set(title="Mean validation MAE and sample SD across seeds", ylabel="Validation MAE (s)")
    ax.legend()
    return fig


def individual_figure(metrics, persistence):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9.4, 4.4), layout="constrained")
    for ax, architecture in zip(axes, ARCH_COLORS):
        rows = metrics.loc[metrics["architecture"].eq(architecture)]
        for seed in STUDY_SEEDS:
            selected = rows.loc[rows["seed"].eq(seed)].sort_values("hidden_size")
            ax.plot(selected["hidden_size"], selected["mae_seconds"], marker=SEED_MARKERS[seed],
                    color=SEED_COLORS[seed], label=str(seed))
        persistence_line(ax, persistence)
        width_axis(ax)
        ax.set_title(architecture.upper())
    axes[0].set_ylabel("Validation MAE (s)")
    fig.suptitle("Validation MAE by seed")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    return fig


def architecture_figure(summary):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9.1, 4.3), layout="constrained")
    for ax, width in zip(axes, WIDTHS):
        rows = summary.loc[summary["hidden_size"].eq(width)].set_index("architecture").reindex(ARCH_COLORS)
        ax.bar(rows.index.str.upper(), rows["mean_mae_seconds"], color=list(ARCH_COLORS.values()))
        persistence_line(ax, rows["persistence_mae_seconds"].iat[0])
        ax.set(title=f"Hidden size {width}", ylim=(0, None))
    axes[0].set_ylabel("Mean validation MAE (s)")
    fig.suptitle("Architecture comparison across hidden sizes")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center")
    return fig


def parameter_figure(summary):
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    for architecture, color in ARCH_COLORS.items():
        rows = summary.loc[summary["architecture"].eq(architecture)]
        ax.scatter(rows["parameter_count"], rows["mean_mae_seconds"], color=color, s=50, label=architecture.upper())
    frontier = summary.loc[summary["pareto_frontier"]].sort_values("parameter_count")
    ax.scatter(frontier["parameter_count"], frontier["mean_mae_seconds"], facecolors="none", edgecolors="#25272B",
               s=132, linewidths=1.1, label="Pareto frontier", zorder=3)
    persistence_line(ax, summary["persistence_mae_seconds"].iat[0])
    ax.set(xscale="log", title="Mean validation MAE and trainable parameter count",
           xlabel="Trainable parameters (log scale)", ylabel="Mean validation MAE (s)")
    ax.legend()
    return fig


def efficiency_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), layout="constrained")
    for ax, (field, label) in zip(axes, (("mean_training_time_seconds", "Mean training duration (s)"),
                                        ("mean_time_per_epoch_seconds", "Mean epoch duration (s)"))):
        for architecture, color in ARCH_COLORS.items():
            rows = summary.loc[summary["architecture"].eq(architecture)].sort_values("hidden_size")
            ax.plot(rows["hidden_size"], rows[field], marker="o", color=color, label=architecture.upper())
        width_axis(ax)
        ax.set_ylabel(label)
    fig.suptitle("Training efficiency by hidden size")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def bootstrap_figure(bootstrap):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    positions = np.arange(len(bootstrap))
    colors = bootstrap["architecture"].map(ARCH_COLORS)
    labels = bootstrap["architecture"].str.upper() + " · width " + bootstrap["hidden_size"].astype(str)
    ax.hlines(positions, bootstrap["ci95_lower_seconds"], bootstrap["ci95_upper_seconds"], color=colors, lw=2)
    ax.scatter(bootstrap["mean_mae_difference_seconds"], positions, color=colors, zorder=3)
    ax.axvline(0, color="#343C49", lw=1, ls="--")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(title="Paired MAE differences and 95% race bootstrap intervals",
           xlabel="Model MAE minus within-architecture width-64 MAE (s)")
    return fig


def make_figures(directory, metrics, summary, bootstrap):
    plots = {
        "mae_vs_hidden_size": partial(mean_figure, summary),
        "individual_seeds": partial(individual_figure, metrics, summary["persistence_mae_seconds"].iat[0]),
        "architecture_by_hidden_size": partial(architecture_figure, summary),
        "mae_vs_parameters": partial(parameter_figure, summary),
        "training_efficiency": partial(efficiency_figure, summary),
        "paired_mae_bootstrap": partial(bootstrap_figure, bootstrap),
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
