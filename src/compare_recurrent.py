"""Compare the six completed recurrent runs and three existing 2024 baselines."""

import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import ACTUAL, MODELS, PREDICTED, regression_metrics
from .dataset import PROCESSED_DIR, load_sequence_split, sequence_directory
from .preprocess import LAP_KEY, ROOT
from .recurrent_evaluation import align_validation, race_metrics, validation_rows
from .recurrent_plots import make_figures
from .training_artifacts import EXPERIMENTS, RESULTS_DIR, save_frame


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect_comparison(run_dir, baseline_dir, reference, sequence_length=5, target_history_length=5):
    missing = [case for case in EXPERIMENTS if not (run_dir / case / "metrics.json").is_file()]
    if missing:
        raise ValueError(f"Complete all six full experiments before comparing. Missing: {', '.join(missing)}")

    all_predictions = []
    all_races = []
    summaries = []
    histories = {}

    def add_case(case, rows, architecture, mode, parameter_count, duration, inference, **details):
        aligned = align_validation(reference, rows)
        scored = validation_rows(reference[LAP_KEY], reference[ACTUAL].to_numpy(),
                                 aligned[PREDICTED].to_numpy())
        summaries.append({
            "model": case, "architecture": architecture, "prediction_mode": mode,
            **regression_metrics(scored[ACTUAL], scored[PREDICTED]), "parameter_count": parameter_count,
            "training_time_seconds": duration, "inference_time_seconds": inference, **details,
        })
        all_predictions.append(scored.assign(model=case))
        all_races.append(race_metrics(scored).assign(model=case))

    controlled_config = None
    for case, (architecture, mode) in EXPERIMENTS.items():
        directory = run_dir / case
        config = read_json(directory / "config.json")
        metrics = read_json(directory / "metrics.json")
        if (config["smoke"] or config["experiment_id"] != case or metrics["experiment_id"] != case
                or (config["architecture"], config["prediction_mode"]) != (architecture, mode)
                or (config["sequence_length"], config["target_history_length"])
                != (sequence_length, target_history_length)):
            raise ValueError(f"{case} does not match its full comparison configuration")
        current = {key: value for key, value in config.items()
                   if key not in {"experiment_id", "architecture", "prediction_mode", "parameter_count"}}
        if controlled_config is not None and current != controlled_config:
            raise ValueError(f"{case} differs in shared settings or sequence data")
        controlled_config = current

        history = pd.read_csv(directory / "history.csv")
        epochs = metrics["epochs_completed"]
        best_epoch = metrics["best_epoch"]
        if (not epochs or epochs > config["epochs"] or history["epoch"].tolist() != list(range(1, epochs + 1))
                or not 1 <= best_epoch <= epochs
                or history.loc[history["validation_mae_seconds"].idxmin(), "epoch"] != best_epoch
                or config["validation_samples"] != len(reference) or metrics["n_samples"] != len(reference)
                or not (epochs == config["epochs"] or history["early_stopping_counter"].iloc[-1] >= config["patience"])):
            raise ValueError(f"{case} has inconsistent or incomplete training history")
        histories[case] = history
        add_case(case, pd.read_csv(directory / "validation_predictions.csv"), architecture, mode,
                 config["parameter_count"], metrics["training_time_seconds"], metrics["inference_time_seconds"],
                 best_epoch=best_epoch, epochs_completed=epochs, device=config["device_name"])
        for field in ("mae_seconds", "rmse_seconds", "r2"):
            if not np.isclose(summaries[-1][field], metrics[field], rtol=1e-9, atol=1e-9):
                raise ValueError(f"{case} metrics differ from the validation predictions")

    baseline_predictions = pd.read_csv(baseline_dir / "baseline_predictions_validation.csv")
    baseline_metrics = pd.read_csv(baseline_dir / "baseline_metrics.csv")
    for model in MODELS:
        rows = baseline_predictions.loc[
            baseline_predictions["model"].eq(model) & baseline_predictions["sequence_length"].eq(sequence_length)
            & baseline_predictions["target_history_length"].eq(target_history_length)
        ]
        timing = baseline_metrics.loc[
            baseline_metrics["model"].eq(model) & baseline_metrics["sequence_length"].eq(sequence_length)
            & baseline_metrics["target_history_length"].eq(target_history_length)
        ]
        if rows.empty or len(timing) != 1:
            raise ValueError(f"Missing unique {model} baseline for the selected history lengths")
        timing = timing.iloc[0]
        parameters = sequence_length * controlled_config["input_size"] + 1 if model == "linear_regression" else 0
        add_case(model, rows, model, None, parameters, timing["training_time_seconds"],
                 timing["inference_time_seconds"], device="CPU")
    summary = pd.DataFrame(summaries)
    persistence = summary.loc[summary["model"].eq("persistence"), "mae_seconds"].item()
    if persistence <= 0:
        raise ValueError("Percentage improvement requires positive persistence MAE")
    summary["mae_improvement_vs_persistence_pct"] = 100 * (persistence - summary["mae_seconds"]) / persistence
    return summary, pd.concat(all_predictions, ignore_index=True), pd.concat(all_races, ignore_index=True), histories


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        validation = load_sequence_split(sequence_directory(PROCESSED_DIR, 5, 5), "validation")
        reference = validation.target_ids.assign(**{ACTUAL: validation.y})
        summary, predictions, races, histories = collect_comparison(RESULTS_DIR, ROOT / "results", reference)
        figure_dir = ROOT / "figures" / "deep_learning"
        figure_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=figure_dir) as staging:
            staging = Path(staging)
            make_figures(staging, summary, predictions, races, histories)
            for path in staging.iterdir():
                path.replace(figure_dir / path.name)
        save_frame(RESULTS_DIR / "comparison_metrics.csv", summary.sort_values("mae_seconds"))
        save_frame(RESULTS_DIR / "comparison_mae_by_race.csv", races)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")
    print(summary.sort_values("mae_seconds").to_string(index=False, float_format=lambda value: f"{value:.6g}"))


if __name__ == "__main__":
    main()
