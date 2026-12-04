"""Publication figures for the completed Phase 6B study."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np

from .preprocess import HISTORY_LENGTHS
from .recurrent_plots import ARCH_COLORS
from .seed_plots import SEED_COLORS, SEED_MARKERS
from .training_artifacts import STUDY_SEEDS


def history_axis(ax):
    ax.set(xticks=HISTORY_LENGTHS, xlabel="Input history (laps)")


def mae_figure(summary):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for offset, (architecture, color) in zip((-0.14, 0, 0.14), ARCH_COLORS.items()):
        rows = summary.loc[summary["architecture"].eq(architecture)].sort_values("sequence_length")
        ax.errorbar(rows["sequence_length"] + offset, rows["mean_mae_seconds"], yerr=rows["std_mae_seconds"],
                    marker="o", color=color, capsize=4, label=architecture.upper())
    ax.axhline(summary["persistence_mae_seconds"].iat[0], color="#343C49", ls="--", label="Persistence")
    history_axis(ax)
    ax.set(title="Mean validation MAE and sample SD across seeds", ylabel="Validation MAE (s)")
    ax.legend()
    return fig


def architecture_figure(summary):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9.1, 4.3), layout="constrained")
    for ax, length in zip(axes, HISTORY_LENGTHS):
        rows = summary.loc[summary["sequence_length"].eq(length)].set_index("architecture").reindex(ARCH_COLORS)
        ax.bar(rows.index.str.upper(), rows["mean_mae_seconds"], color=list(ARCH_COLORS.values()))
        ax.axhline(rows["persistence_mae_seconds"].iat[0], color="#343C49", ls="--", label="Persistence")
        ax.set(title=f"{length} laps", ylim=(0, None))
    axes[0].set_ylabel("Mean validation MAE (s)")
    fig.suptitle("Architecture comparison by history length")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center")
    return fig


def individual_figure(metrics, persistence):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9.4, 4.4), layout="constrained")
    for ax, architecture in zip(axes, ARCH_COLORS):
        rows = metrics.loc[metrics["architecture"].eq(architecture)]
        for seed in STUDY_SEEDS:
            selected = rows.loc[rows["seed"].eq(seed)].sort_values("sequence_length")
            ax.plot(selected["sequence_length"], selected["mae_seconds"], marker=SEED_MARKERS[seed],
                    color=SEED_COLORS[seed], label=str(seed))
        ax.axhline(persistence, color="#343C49", ls="--", label="Persistence")
        history_axis(ax)
        ax.set_title(architecture.upper())
    axes[0].set_ylabel("Validation MAE (s)")
    fig.suptitle("Validation results by seed")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    return fig


def improvement_figure(summary):
    fig, ax = plt.subplots(figsize=(8.4, 4.5), layout="constrained")
    positions = np.arange(len(HISTORY_LENGTHS))
    for offset, (architecture, color) in zip((-0.23, 0, 0.23), ARCH_COLORS.items()):
        rows = summary.loc[summary["architecture"].eq(architecture)].sort_values("sequence_length")
        ax.bar(positions + offset, rows["mae_improvement_vs_persistence_pct"], width=0.22,
               color=color, label=architecture.upper())
    ax.axhline(0, color="#343C49", lw=1)
    ax.set_xticks(positions, HISTORY_LENGTHS)
    ax.set(title="Validation MAE improvement over common-cohort persistence",
           xlabel="Input history (laps)", ylabel="Relative MAE improvement (%)")
    ax.legend()
    return fig


def efficiency_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), layout="constrained")
    for ax, (field, label) in zip(axes, (("mean_training_time_seconds", "Mean training duration (s)"),
                                        ("mean_time_per_epoch_seconds", "Mean time per epoch (s)"))):
        for architecture, color in ARCH_COLORS.items():
            rows = summary.loc[summary["architecture"].eq(architecture)].sort_values("sequence_length")
            ax.plot(rows["sequence_length"], rows[field], marker="o", color=color, label=architecture.upper())
        history_axis(ax)
        ax.set_ylabel(label)
    fig.suptitle("Training efficiency by input history")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def bootstrap_figure(bootstrap):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.8), layout="constrained")
    for ax, group, title in zip(axes, ("persistence", "five_laps"), ("Against persistence", "Against 5 laps")):
        rows = bootstrap.loc[bootstrap["comparison"].eq(group)]
        positions = np.arange(len(rows))
        colors = rows["architecture"].map(ARCH_COLORS)
        labels = rows["architecture"].str.upper() + " · " + rows["sequence_length"].astype(str) + " laps"
        ax.hlines(positions, rows["ci95_lower_seconds"], rows["ci95_upper_seconds"], color=colors, lw=2)
        ax.scatter(rows["mean_mae_difference_seconds"], positions, color=colors, zorder=3)
        ax.axvline(0, color="#343C49", lw=1, ls="--")
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set(title=title, xlabel="Model MAE minus reference MAE (s)")
    fig.suptitle("Paired MAE differences and 95% race bootstrap intervals")
    return fig


def make_figures(directory, metrics, summary, bootstrap):
    plots = {
        "mae_vs_sequence_length": partial(mae_figure, summary),
        "architecture_by_history_length": partial(architecture_figure, summary),
        "individual_seeds": partial(individual_figure, metrics, summary["persistence_mae_seconds"].iat[0]),
        "improvement_vs_persistence": partial(improvement_figure, summary),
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
