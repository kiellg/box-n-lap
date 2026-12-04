"""Generate Box n' Lap README figures from saved results and training histories."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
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


def load_history(directory):
    history = pd.read_csv(directory / "history.csv", index_col="epoch")
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    best = metrics["best_epoch"]
    stop = metrics["epochs_completed"]
    if not history.index.equals(pd.RangeIndex(1, stop + 1)) or best != history["validation_mae_seconds"].idxmin():
        raise ValueError(f"History does not match saved checkpoint and stopping epochs: {directory}")
    return history, best


def mark_epochs(ax, values, best, color):
    ax.plot(best, values.at[best], marker="o", color=color, markerfacecolor="white",
            linestyle="none", label="Selected by validation MAE", zorder=4, clip_on=False)
    ax.plot(values.index[-1], values.iat[-1], marker="s", color=color, markerfacecolor="white",
            linestyle="none", label="Stopping epoch", zorder=4, clip_on=False)


def plot_losses(ax, label, history, best):
    ax.plot(history.index, history["training_loss"], color="#34658D", label="Training loss")
    ax.plot(history.index, history["validation_loss"], color="#AE5C20", label="Validation loss")
    mark_epochs(ax, history["validation_loss"], best, "#424242")
    ax.set(title=f"{label}\nSelected: {best} | Stopped: {history.index[-1]}", xlabel="Epoch",
           xlim=(history.index[0], history.index[-1]))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))


def architecture_losses(runs):
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.7), sharey=True, layout="constrained")
    fig.suptitle("Full-feature residual training at hidden size 64 (seed 42)")
    for ax, (label, (history, best)) in zip(axes, runs.items()):
        plot_losses(ax, label, history, best)
    axes[0].set_ylabel("Huber loss\n(standardized target units)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=10)
    return fig


def lstm_fitting(full, lap_only, persistence_mae):
    fig, axes = plt.subplot_mosaic([["full", "lap_only"], ["mae", "mae"]],
                                   figsize=(8.7, 6.9), layout="constrained")
    fig.suptitle("LSTM fitting with full features and lap time alone (seed 42)")
    axes["lap_only"].sharey(axes["full"])
    axes["lap_only"].tick_params(labelleft=False)
    for key, label, (history, best) in (("full", "A. FULL (DL05)", full),
                                        ("lap_only", "B. LAPONLY", lap_only)):
        plot_losses(axes[key], label, history, best)
    axes["full"].set_ylabel("Huber loss\n(standardized target units)")
    fig.legend(*axes["full"].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=10)

    ax = axes["mae"]
    maelines = []
    for label, color, (history, best) in (("FULL", ARCH_COLORS["rnn"], full),
                                          ("LAPONLY", ARCH_COLORS["lstm"], lap_only)):
        mae = history["validation_mae_seconds"]
        line, = ax.plot(mae.index, mae, color=color, label=label)
        maelines.append(line)
        mark_epochs(ax, mae, best, color)
    reference = ax.axhline(persistence_mae, color=BASELINE_COLOR, linestyle="--",
                          linewidth=1, label="Persistence")
    ax.set(title="C. Checkpoint selection by validation MAE", xlabel="Epoch", ylabel="Validation MAE (s)",
           xlim=(min(full[0].index[0], lap_only[0].index[0]), max(full[0].index[-1], lap_only[0].index[-1])))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.legend(handles=[*maelines, reference], loc="lower left", ncols=3, fontsize=10)
    return fig


def learning_curves():
    recurrent = RESULTS.parent / "deep_learning"
    runs = {f"{architecture} ({case})": load_history(recurrent / case)
            for architecture, case in (("RNN", "DL04"), ("LSTM", "DL05"), ("GRU", "DL06"))}
    lap_only = load_history(RESULTS.parent / "feature_ablation" / "runs" / "ABL_LSTM_LAPONLY_S42")
    baselines = pd.read_csv(RESULTS.parent / "baseline_metrics.csv")
    persistence = baselines.loc[baselines["model"].eq("persistence") & baselines["sequence_length"].eq(5)
                                & baselines["target_history_length"].eq(5), "mae_seconds"].item()
    return {
        "residual_training_validation_loss": architecture_losses(runs),
        "lstm_feature_ablation_fitting": lstm_fitting(runs["LSTM (DL05)"], lap_only, persistence),
    }


def held_out_figures():
    summary = pd.read_csv(RESULTS / "configuration_summary.csv", index_col="configuration")
    bootstrap = pd.read_csv(RESULTS / "paired_race_bootstrap.csv", index_col="configuration")
    evaluation = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    primary = evaluation["primary_comparison"]["configuration"]
    return {
        "held_out_model_comparison": held_out_comparison(summary, primary),
        "relative_mae_improvement": relative_improvement(summary, primary),
        "paired_race_bootstrap": paired_intervals(bootstrap, summary, primary),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-curves", action="store_true",
                        help="Render the two training-dynamics figures instead of the held-out summary figures")
    options = parser.parse_args(argv)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = learning_curves() if options.learning_curves else held_out_figures()
        for name, figure in figures.items():
            figure.savefig(OUTPUT / f"{name}.png", dpi=300, metadata={"Title": f"Box n' Lap | {name.replace('_', ' ')}"})
            plt.close(figure)


if __name__ == "__main__":
    main()
