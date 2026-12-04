"""Fit Box N' Lap baselines on 2022-2023 and score the 2024 validation split."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if __package__:
    from .dataset import (
        PROCESSED_DIR, add_sequence_arguments, check_split_years, load_sequence_split, sequence_directory, sequence_lengths,
    )
    from .preprocess import LAP_KEY, ROOT
else:
    from dataset import (
        PROCESSED_DIR, add_sequence_arguments, check_split_years, load_sequence_split, sequence_directory, sequence_lengths,
    )
    from preprocess import LAP_KEY, ROOT


MODELS = {"persistence": "Persistence", "moving_average": "Moving average", "linear_regression": "Linear regression"}
COLORS = {"persistence": "#526A93", "moving_average": "#B97420", "linear_regression": "#157A70"}
EXAMPLE = (2024, "Bahrain Grand Prix", "VER")
ACTUAL = "actual_lap_time_seconds"
PREDICTED = "predicted_lap_time_seconds"
ERROR = "error_seconds"
ABS_ERROR = "absolute_error_seconds"


def predict_persistence(lap_time_history):
    return lap_time_history[:, -1].copy()


def predict_moving_average(lap_time_history):
    return lap_time_history.mean(axis=1)


def regression_metrics(actual, predicted):
    return {
        "mae_seconds": mean_absolute_error(actual, predicted),
        "rmse_seconds": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": r2_score(actual, predicted) if len(actual) >= 2 else None,
        "n_samples": len(actual),
    }


def load_baseline_splits(processed_dir, sequence_length, target_history_length):
    directory = sequence_directory(processed_dir, sequence_length, target_history_length)
    if not (directory / "preprocessing.json").is_file():
        raise ValueError(f"Missing sequence artifacts in {directory}. Run src/dataset.py with the same options first.")
    metadata = json.loads((directory / "preprocessing.json").read_text(encoding="utf-8"))
    if (metadata["sequence_length"], metadata["target_history_length"]) != (sequence_length, target_history_length):
        raise ValueError("Sequence artifact configuration does not match the selected options")
    train = load_sequence_split(directory, "train")
    validation = load_sequence_split(directory, "validation")
    for split, data in (("train", train), ("validation", validation)):
        if list(data.X.shape) != metadata["splits"][split]["X_shape"]:
            raise ValueError(f"{split} arrays do not match preprocessing metadata")
    return train, validation


def evaluate_baselines(train, validation, sequence_length, target_history_length=None):
    sequence_length, target_history_length = sequence_lengths(sequence_length, target_history_length)
    check_split_years(train.target_ids["Year"], "train")
    check_split_years(validation.target_ids["Year"], "validation")
    if train.X.shape[1:] != validation.X.shape[1:] or train.X.shape[1] != sequence_length:
        raise ValueError("Train and validation arrays must share the selected feature and history dimensions")

    train_flat = train.X.reshape(len(train.y), -1)
    validation_flat = validation.X.reshape(len(validation.y), -1)
    regression = LinearRegression()
    started = perf_counter()
    regression.fit(train_flat, train.y)
    fit_time = perf_counter() - started
    cases = (
        ("persistence", predict_persistence, validation.lap_time_history, None),
        ("moving_average", predict_moving_average, validation.lap_time_history, None),
        ("linear_regression", regression.predict, validation_flat, fit_time),
    )
    metrics = []
    predictions = []
    for model, predict, features, training_time in cases:
        started = perf_counter()
        predicted = predict(features)
        inference_time = perf_counter() - started
        configuration = {"model": model, "sequence_length": sequence_length, "target_history_length": target_history_length}
        metrics.append({**configuration, **regression_metrics(validation.y, predicted),
                        "training_time_seconds": training_time, "inference_time_seconds": inference_time})
        errors = predicted - validation.y
        predictions.append(validation.target_ids.assign(
            **configuration, **{ACTUAL: validation.y, PREDICTED: predicted, ERROR: errors, ABS_ERROR: abs(errors)},
        ))
    predictions = pd.concat(predictions, ignore_index=True)
    by_race = predictions.groupby(["model", "sequence_length", "target_history_length", "Year", "EventName"],
                                  sort=False, as_index=False).agg(mae_seconds=(ABS_ERROR, "mean"), n_samples=(ABS_ERROR, "size"))
    return pd.DataFrame(metrics), predictions, by_race


def update_experiment_log(path, metrics):
    updates = {}
    for row in metrics.itertuples(index=False):
        experiment_id = f"baseline_{row.model}_{row.sequence_length}_targets_{row.target_history_length}"
        updates[experiment_id] = {
            "experiment_id": experiment_id, "model": row.model, "sequence_length": row.sequence_length,
            "validation_mae": row.mae_seconds, "validation_rmse": row.rmse_seconds, "validation_r2": row.r2,
            "training_time": "" if pd.isna(row.training_time_seconds) else row.training_time_seconds,
            "notes": (f"Train 2022-2023, validation 2024, target history {row.target_history_length}, "
                      f"{row.n_samples} targets, inference {row.inference_time_seconds:.6g} s"),
        }
    write_experiment_rows(path, updates)


def write_experiment_rows(path, updates):
    """Replace matching rows and retain columns used by other experiment types."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        previous = list(reader)
    fields = list(dict.fromkeys([*fields, *(field for row in updates.values() for field in row)]))
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / path.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in previous if row["experiment_id"] not in updates)
            writer.writerows(updates.values())
        staged.replace(path)


def comparison_figure(metrics):
    fig, ax = plt.subplots(figsize=(7.9, 4.4), layout="constrained")
    positions = np.arange(len(metrics))
    for offset, field, label, color in ((-0.18, "mae_seconds", "MAE", COLORS["persistence"]),
                                         (0.18, "rmse_seconds", "RMSE", COLORS["linear_regression"])):
        bars = ax.bar(positions + offset, metrics[field], width=0.34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{value:.3f}" for value in metrics[field]], padding=4)
    ax.set(title="Next-lap forecasting error on 2024 validation laps", ylabel="Error (s)",
           ylim=(0, metrics["rmse_seconds"].max() * 1.23))
    ax.set_xticks(positions, metrics["model"].map(MODELS))
    ax.legend(loc="upper left", ncol=2)
    return fig


def prediction_figure(predictions):
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.5), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Actual and predicted lap times on 2024 validation laps")
    low, high = np.quantile(predictions[[ACTUAL, PREDICTED]].to_numpy(), [0.005, 0.995])
    for ax, (model, title) in zip(axes, MODELS.items()):
        rows = predictions.loc[predictions["model"].eq(model)]
        visible = rows[ACTUAL].between(low, high) & rows[PREDICTED].between(low, high)
        ax.scatter(rows.loc[visible, ACTUAL], rows.loc[visible, PREDICTED], color=COLORS[model], s=4, alpha=0.20, linewidths=0)
        ax.plot([low, high], [low, high], color="#363C45", lw=1, ls="--")
        ax.set(title=title, xlabel="Actual lap time (s)", xlim=(low, high), ylim=(low, high), aspect="equal")
        ax.text(0.04, 0.95, f"{(~visible).sum():,} outside view", transform=ax.transAxes, va="top", fontsize=8)
    axes[0].set_ylabel("Predicted lap time (s)")
    return fig


def residual_figure(predictions):
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    low, high = predictions[ERROR].quantile([0.005, 0.995])
    bins = np.linspace(low, high, 55)
    for model, title in MODELS.items():
        residuals = predictions.loc[predictions["model"].eq(model), ERROR]
        counts, _ = np.histogram(residuals, bins)
        ax.stairs(counts / len(residuals), bins, lw=1.5, color=COLORS[model],
                  label=f"{title} ({len(residuals) - counts.sum():,} outside view)")
    ax.axvline(0, color="#363C45", lw=0.9, ls="--")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set(title="Prediction residuals on 2024 validation laps", xlabel="Predicted minus actual lap time (s)",
           ylabel="Share of validation laps per bin")
    ax.legend()
    return fig


def race_figure(by_race):
    values = by_race.pivot(index="EventName", columns="model", values="mae_seconds").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(8.8, 8.4), layout="constrained")
    positions = np.arange(len(values))
    for offset, (model, title) in zip((-0.20, 0, 0.20), MODELS.items()):
        ax.scatter(values[model], positions + offset, color=COLORS[model], s=29, label=title)
    ax.set_yticks(positions, [event.removesuffix(" Grand Prix") for event in values.index])
    ax.set(title="Validation MAE by 2024 Grand Prix", xlabel="Mean absolute error (s)", xlim=(0, None))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


def progression_figure(predictions):
    year, event, driver = EXAMPLE
    rows = predictions.loc[predictions["Year"].eq(year) & predictions["EventName"].eq(event)
                           & predictions["Driver"].eq(driver)]
    if rows.empty:
        raise ValueError(f"No validation targets for the documented progression example {year} {event} {driver}")
    actual = rows.drop_duplicates("LapNumber").set_index("LapNumber")[ACTUAL]
    lap_numbers = range(int(actual.index.min()), int(actual.index.max()) + 1)
    fig, ax = plt.subplots(figsize=(10.0, 4.6), layout="constrained")
    ax.plot(lap_numbers, actual.reindex(lap_numbers), color="#222630", lw=1.7, marker="o", ms=3.5, label="Actual")
    for model, title in MODELS.items():
        forecast = rows.loc[rows["model"].eq(model)].set_index("LapNumber")[PREDICTED]
        ax.plot(lap_numbers, forecast.reindex(lap_numbers), color=COLORS[model], lw=1.1, marker=".", ms=3.5, label=title)
    ax.set(title=f"{driver} next-lap forecasts at the {year} {event} ({len(actual)} targets)",
           xlabel="Target race lap", ylabel="Lap time (s)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4)
    return fig


def write_results(results_dir, figure_dir, metrics, predictions, by_race):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "axes.axisbelow": True, "grid.color": "#D9E0E7", "legend.frameon": False})
    figures = {
        "metric_comparison": comparison_figure(metrics), "actual_vs_predicted": prediction_figure(predictions),
        "residual_distributions": residual_figure(predictions), "mae_by_race": race_figure(by_race),
        "validation_lap_progression": progression_figure(predictions),
    }
    tables = {"baseline_metrics.csv": metrics, "baseline_predictions_validation.csv": predictions,
              "baseline_metrics_by_race.csv": by_race}
    results_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results_dir) as table_stage, TemporaryDirectory(dir=figure_dir) as figure_stage:
        for name, frame in tables.items():
            frame.to_csv(Path(table_stage) / name, index=False)
        for name, figure in figures.items():
            figure.savefig(Path(figure_stage) / f"{name}.png", dpi=300)
            plt.close(figure)
        for name in tables:
            (Path(table_stage) / name).replace(results_dir / name)
        for name in figures:
            filename = f"{name}.png"
            (Path(figure_stage) / filename).replace(figure_dir / filename)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_sequence_arguments(parser)
    args = parser.parse_args(argv)
    try:
        length, cohort = sequence_lengths(args.sequence_length, args.target_history_length)
        train, validation = load_baseline_splits(PROCESSED_DIR, length, cohort)
        metrics, predictions, by_race = evaluate_baselines(train, validation, length, cohort)
        # Concurrent runs share fixed output paths and the experiment log.
        with closing(sqlite3.connect(PROCESSED_DIR / "baseline_output_lock.sqlite", timeout=30)) as lock:
            lock.execute("BEGIN IMMEDIATE")
            write_results(ROOT / "results", ROOT / "figures" / "baseline", metrics, predictions, by_race)
            update_experiment_log(ROOT / "experiments" / "experiment_log.csv", metrics)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Baseline evaluation failed: {error}\n")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
