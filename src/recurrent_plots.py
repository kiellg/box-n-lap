"""Publication figures for the completed 2024 validation comparison."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .baseline import ACTUAL, ERROR, EXAMPLE, MODELS, PREDICTED
from .training_artifacts import EXPERIMENTS


ARCH_COLORS = {"rnn": "#34658D", "lstm": "#157964", "gru": "#AE5C20"}
LABELS = {case: f"{arch.upper()} {mode}" for case, (arch, mode) in EXPERIMENTS.items()} | MODELS
COLORS = {case: ARCH_COLORS[arch] for case, (arch, _) in EXPERIMENTS.items()} | {
    "persistence": "#303540", "moving_average": "#737984", "linear_regression": "#9A6888",
}


def style(case):
    return "--" if case in EXPERIMENTS and EXPERIMENTS[case][1] == "residual" else "-"


def history_figures(histories):
    loss_figure, loss_axes = plt.subplots(2, 3, sharex=True, figsize=(10, 6), layout="constrained")
    mae_figure, mae_ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    for loss_ax, (case, history) in zip(loss_axes.flat, histories.items()):
        epochs = history["epoch"]
        loss_ax.plot(epochs, history["training_loss"], color="#34658D", label="Training")
        loss_ax.plot(epochs, history["validation_loss"], color="#AE5C20", label="Validation")
        loss_ax.set_title(LABELS[case])
        mae = history["validation_mae_seconds"]
        mae_ax.plot(epochs, mae, color=COLORS[case], ls=style(case), label=LABELS[case])
        best = mae.idxmin()
        mae_ax.scatter(epochs.loc[best], mae.loc[best], color=COLORS[case], s=22, zorder=3)
    loss_figure.suptitle("Training and validation loss")
    loss_figure.supxlabel("Epoch")
    loss_figure.supylabel("Huber loss (standardized target units)")
    loss_axes[0, 0].legend()
    mae_ax.set(title="2024 validation MAE by epoch", xlabel="Epoch", ylabel="MAE (s)")
    mae_figure.legend(*mae_ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return loss_figure, mae_figure


def architecture_figure(summary):
    data = summary.loc[summary["prediction_mode"].notna()]
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 4), layout="constrained")
    for ax, (mode, rows) in zip(axes, data.groupby("prediction_mode", sort=False)):
        ax.bar(rows["architecture"].str.upper(), rows["mae_seconds"], color=rows["architecture"].map(ARCH_COLORS))
        ax.set(title=mode.capitalize(), ylim=(0, data["mae_seconds"].max() * 1.12))
    axes[0].set_ylabel("Validation MAE (s)")
    figure.suptitle("Recurrent architecture comparison")
    return figure


def mode_figure(summary):
    data = summary.loc[summary["prediction_mode"].notna()]
    values = data.pivot(index="architecture", columns="prediction_mode", values="mae_seconds").reindex(ARCH_COLORS)
    difference = values["residual"] - values["direct"]
    figure, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.barh(difference.index.str.upper(), difference, color=difference.index.map(ARCH_COLORS))
    ax.axvline(0, color="#303540", lw=1)
    ax.set(title="Change in validation MAE under residual prediction",
           xlabel="Residual MAE minus direct MAE (s)")
    return figure


def reference_figure(summary):
    data = summary.sort_values("mae_seconds", ascending=False)
    figure, ax = plt.subplots(figsize=(8, 5.3), layout="constrained")
    bars = ax.barh(data["model"].map(LABELS), data["mae_seconds"], color=data["model"].map(COLORS))
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set(title="2024 validation MAE against reference baselines", xlabel="MAE (s)",
           xlim=(0, data["mae_seconds"].max() * 1.20))
    return figure


def parameter_figure(summary):
    data = summary.loc[summary["prediction_mode"].notna()]
    figure, ax = plt.subplots(figsize=(7.7, 4.5), layout="constrained")
    for mode, marker in (("direct", "o"), ("residual", "D")):
        rows = data.loc[data["prediction_mode"].eq(mode)]
        ax.scatter(rows["parameter_count"], rows["mae_seconds"], c=rows["model"].map(COLORS),
                   marker=marker, label=mode.capitalize(), s=58)
    for arch, rows in data.groupby("architecture"):
        parameters = rows["parameter_count"].iloc[0]
        ax.annotate(arch.upper(), (parameters, rows["mae_seconds"].max()), xytext=(0, 9),
                    textcoords="offset points", ha="center")
    ax.margins(x=0.15, y=0.22)
    ax.set(title="Validation error and parameter count", xlabel="Trainable parameters", ylabel="MAE (s)")
    ax.legend()
    return figure


def residual_figure(predictions):
    low, high = predictions[ERROR].quantile([0.005, 0.995])
    if low == high:
        low, high = low - 0.5, high + 0.5
    bins = np.linspace(low, high, 55)
    figure, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(12, 4), layout="constrained")
    groups = ([case for case, (_, value) in EXPERIMENTS.items() if value == "direct"],
              [case for case, (_, value) in EXPERIMENTS.items() if value == "residual"], list(MODELS))
    for ax, title, cases in zip(axes, ("Direct", "Residual", "Baselines"), groups):
        for case in cases:
            errors = predictions.loc[predictions["model"].eq(case), ERROR]
            counts, _ = np.histogram(errors, bins)
            ax.stairs(counts / len(errors), bins, color=COLORS[case], ls=style(case),
                      label=f"{LABELS[case]} ({len(errors) - counts.sum():,})")
        ax.axvline(0, color="#303540", lw=0.8, ls=":")
        ax.set_title(title)
        ax.legend(title="Laps outside view", fontsize=8)
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    figure.suptitle("Validation residual distributions")
    figure.supxlabel("Predicted minus actual lap time (s)")
    figure.supylabel("Share of all model predictions per bin")
    return figure


def race_figure(races):
    table = races.pivot(index="EventName", columns="model", values="mae_seconds").reindex(columns=LABELS)
    figure, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    image = ax.imshow(table.to_numpy(), aspect="auto", cmap="cividis")
    ax.set_xticks(range(len(table.columns)), [LABELS[case] for case in table], rotation=35, ha="right")
    ax.set_yticks(range(len(table)), table.index.str.removesuffix(" Grand Prix"))
    ax.set_title("2024 validation MAE by Grand Prix")
    ax.grid(False)
    figure.colorbar(image, ax=ax, label="MAE (s)", shrink=0.75)
    return figure


def progression_figure(predictions):
    year, event, driver = EXAMPLE
    rows = predictions.loc[predictions["Year"].eq(year) & predictions["EventName"].eq(event)
                           & predictions["Driver"].eq(driver)]
    if rows.empty:
        raise ValueError(f"No validation targets for the documented progression example {year} {event} {driver}")
    actual = rows.drop_duplicates("LapNumber").set_index("LapNumber")[ACTUAL]
    laps = range(int(actual.index.min()), int(actual.index.max()) + 1)
    figure, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6), layout="constrained")
    groups = {arch.upper(): [case for case, (name, _) in EXPERIMENTS.items() if name == arch] for arch in ARCH_COLORS}
    groups["Baselines"] = list(MODELS)
    for ax, (label, cases) in zip(axes.flat, groups.items()):
        ax.plot(laps, actual.reindex(laps), color="#20232B", marker="o", ms=3, lw=1.6, label="Actual")
        for case in cases:
            forecast = rows.loc[rows["model"].eq(case)].set_index("LapNumber")[PREDICTED]
            ax.plot(laps, forecast.reindex(laps), color=COLORS[case], ls=style(case), lw=1, label=LABELS[case])
        ax.set_title(label)
        ax.legend(fontsize=8)
    figure.suptitle(f"{driver} next-lap forecasts at the {year} {event}")
    figure.supxlabel("Target race lap")
    figure.supylabel("Lap time (s)")
    return figure


def make_figures(directory, summary, predictions, races, histories):
    settings = {
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#DEE4EB", "legend.frameon": False,
    }
    with plt.rc_context(settings):
        loss, mae = history_figures(histories)
        figures = {
            "training_validation_loss": loss, "validation_mae_by_epoch": mae,
            "recurrent_architectures": architecture_figure(summary), "direct_vs_residual": mode_figure(summary),
            "reference_baselines": reference_figure(summary), "mae_vs_parameter_count": parameter_figure(summary),
            "residual_distributions": residual_figure(predictions), "mae_by_grand_prix": race_figure(races),
            "actual_vs_predicted_progression": progression_figure(predictions),
        }
        try:
            for name, figure in figures.items():
                figure.savefig(directory / f"{name}.png", dpi=300)
        finally:
            for figure in figures.values():
                plt.close(figure)
