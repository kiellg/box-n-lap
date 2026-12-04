"""Plot the completed feature-ablation and residual diagnostic results."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .feature_ablation import FEATURE_COUNTS
from .recurrent_plots import ARCH_COLORS
from .seed_plots import SEED_COLORS, SEED_MARKERS
from .training_artifacts import STUDY_SEEDS


FEATURE_SETS = list(FEATURE_COUNTS)


def feature_axis(ax, names=FEATURE_SETS):
    ax.set_xticks(np.arange(len(names)), names)


def architecture_bars(ax, rows, field, names=FEATURE_SETS):
    for offset, (architecture, color) in zip((-0.25, 0, 0.25), ARCH_COLORS.items()):
        values = rows.loc[rows["architecture"].eq(architecture)].set_index("feature_set").reindex(names)
        ax.bar(np.arange(len(names)) + offset, values[field], color=color, width=0.23, label=architecture.upper())
    feature_axis(ax, names)


def mean_figure(summary):
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    for offset, (arch, color) in zip((-0.2, 0, 0.2), ARCH_COLORS.items()):
        rows = summary.loc[summary["architecture"].eq(arch)].set_index("feature_set").reindex(FEATURE_SETS)
        ax.errorbar(np.arange(len(rows)) + offset, rows["mean_mae_seconds"], yerr=rows["std_mae_seconds"],
                    fmt="o", color=color, capsize=4, label=arch.upper())
    ax.axhline(summary["persistence_mae_seconds"].iat[0], color="#343C49", ls="--", label="Persistence")
    feature_axis(ax)
    ax.set(title="Mean validation MAE and sample SD across seeds", ylabel="Validation MAE (s)")
    ax.legend()
    return fig


def seeds_figure(seeds, persistence):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 4.4), layout="constrained")
    for ax, architecture in zip(axes, ARCH_COLORS):
        rows = seeds.loc[seeds["architecture"].eq(architecture)]
        for seed in STUDY_SEEDS:
            values = rows.loc[rows["seed"].eq(seed)].set_index("feature_set").reindex(FEATURE_SETS)
            ax.plot(range(len(FEATURE_SETS)), values["mae_seconds"], marker=SEED_MARKERS[seed],
                    color=SEED_COLORS[seed], label=str(seed))
        ax.axhline(persistence, color="#343C49", ls="--", label="Persistence")
        feature_axis(ax)
        ax.tick_params(axis="x", labelrotation=25)
        ax.set_title(architecture.upper())
    axes[0].set_ylabel("Validation MAE (s)")
    fig.suptitle("Validation MAE by seed and feature set")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    return fig


def difference_figure(summary):
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    architecture_bars(ax, summary, "mae_difference_vs_full_seconds", FEATURE_SETS[1:])
    ax.axhline(0, color="#343C49", lw=1)
    ax.set(title="Change in mean validation MAE after ablation", ylabel="Ablated MAE minus full-feature MAE (s)")
    ax.legend()
    return fig


def bootstrap_figure(bootstrap):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.1), layout="constrained")
    against_persistence = bootstrap["reference_configuration"].eq("persistence")
    for ax, mask, title in zip(axes, (~against_persistence, against_persistence),
                               ("Against full features", "Against persistence")):
        rows = bootstrap.loc[mask]
        positions = np.arange(len(rows))
        colors = rows["architecture"].map(ARCH_COLORS)
        ax.hlines(positions, rows["ci95_lower_seconds"], rows["ci95_upper_seconds"], color=colors, lw=2)
        ax.scatter(rows["mean_mae_difference_seconds"], positions, color=colors, zorder=3)
        ax.axvline(0, color="#343C49", ls="--", lw=1)
        ax.set_yticks(positions, rows["architecture"].str.upper() + " · " + rows["feature_set"])
        ax.invert_yaxis()
        ax.set(title=title, xlabel="Model MAE minus reference MAE (s)")
    fig.suptitle("Paired MAE differences and 95% race bootstrap intervals")
    return fig


def dimensions_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    inputs = summary.groupby("feature_set")["input_size"].first().reindex(FEATURE_SETS)
    bars = axes[0].bar(range(len(inputs)), inputs, color="#405E78")
    axes[0].bar_label(bars, padding=3)
    axes[0].set_ylim(0, inputs.max() * 1.16)
    feature_axis(axes[0])
    architecture_bars(axes[1], summary, "parameter_count")
    axes[0].set_ylabel("Encoded input columns")
    axes[1].set_ylabel("Trainable parameters")
    axes[1].legend()
    fig.suptitle("Input dimensions and model parameters")
    return fig


def distributions_figure(actual, corrections):
    low, high = np.quantile(actual, [0.01, 0.99])
    if low == high:
        low, high = low - 0.1, high + 0.1
    edges = np.linspace(low, high, 71)
    actual_hist, _ = np.histogram(actual, bins=edges)
    fig, axes = plt.subplots(3, 4, sharex=True, sharey=True, figsize=(13, 7.8), layout="constrained")
    for row, (architecture, color) in enumerate(ARCH_COLORS.items()):
        for col, feature_set in enumerate(FEATURE_SETS):
            ax = axes[row, col]
            predicted = np.concatenate(corrections[f"ABL_{architecture.upper()}_{feature_set}"])
            hist, _ = np.histogram(predicted, bins=edges)
            ax.stairs(actual_hist / len(actual), edges, color="#343C49", label="Actual", lw=1.1)
            ax.stairs(hist / len(predicted), edges, color=color, label="Predicted", lw=1.35)
            outside = 100 * (1 - hist.sum() / len(predicted))
            ax.text(0.97, 0.93, f"{outside:.1f}% predicted outside", ha="right", va="top",
                    transform=ax.transAxes, fontsize=7.5)
            if row == 0:
                ax.set_title(feature_set)
            if col == 0:
                ax.set_ylabel(architecture.upper())
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.suptitle(f"Predicted and actual lap-time changes · central 98% of actual changes ({actual_hist.sum():,} shown)")
    fig.supxlabel("Change from last completed lap (s)")
    fig.supylabel("Share of observations per bin")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    return fig


def magnitude_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")
    architecture_bars(axes[0], summary, "mean_absolute_correction_seconds")
    architecture_bars(axes[1], summary, "fraction_below_0_01_seconds")
    axes[0].set_ylabel("Mean absolute correction (s)")
    axes[1].set_ylabel("Share with absolute correction below 0.01 s")
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.suptitle("Predicted correction magnitude by architecture")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def make_figures(directory, seeds, summary, bootstrap, diagnostics, actual, corrections):
    plots = {
        "mean_mae_by_feature_set": partial(mean_figure, summary),
        "individual_seeds": partial(seeds_figure, seeds, summary["persistence_mae_seconds"].iat[0]),
        "mae_difference_vs_full": partial(difference_figure, summary),
        "paired_mae_bootstrap": partial(bootstrap_figure, bootstrap),
        "inputs_and_parameters": partial(dimensions_figure, summary),
        "predicted_and_actual_change_distributions": partial(distributions_figure, actual, corrections),
        "correction_magnitude": partial(magnitude_figure, diagnostics),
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
