"""Verify and compare the three-seed recurrent study on 2024 validation."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .baseline import ACTUAL, PREDICTED, load_baseline_splits, regression_metrics
from .dataset import PROCESSED_DIR, sequence_directory, split_digest
from .preprocess import ROOT
from .recurrent_evaluation import TargetTransform, align_validation
from .training_artifacts import (
    EXPERIMENTS, PHASE5_SETTINGS, RESULTS_DIR, SEED_RUNS, STUDY_SEEDS, load_checkpoint, read_completed_history,
    read_json, save_frame, verify_seed_variant,
)


RACE_KEY = ["Year", "EventName"]
RESIDUAL_CASES = [case for case, (_, mode) in EXPERIMENTS.items() if mode == "residual"]
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 401


@dataclass
class StudyData:
    reference: pd.DataFrame
    persistence_errors: np.ndarray
    settings: dict
    transforms: dict
    persistence_predictions: np.ndarray | None = None


@dataclass
class CompletedRun:
    config: dict
    metrics: dict
    absolute_errors: np.ndarray
    predictions: np.ndarray | None = None
    history: pd.DataFrame | None = None


def load_study_data(processed_dir, baseline_dir, splits=None):
    train, validation = splits if splits is not None else load_baseline_splits(processed_dir, 5, 5)
    features = read_json(sequence_directory(processed_dir, 5, 5) / "preprocessing.json")["feature_names"]
    reference = validation.target_ids.assign(**{ACTUAL: validation.y})
    rows = pd.read_csv(baseline_dir / "baseline_predictions_validation.csv")
    persistence = align_validation(reference, rows.loc[rows["model"].eq("persistence")
                                                     & rows["sequence_length"].eq(5)
                                                     & rows["target_history_length"].eq(5)])
    if not np.allclose(persistence[PREDICTED], validation.lap_time_history[:, -1], atol=1e-9, rtol=0):
        raise ValueError("Stored persistence predictions differ from the last completed lap times")
    settings = {
        **PHASE5_SETTINGS, "sequence_length": 5, "target_history_length": 5, "smoke": False,
        "feature_names": features, "input_size": len(features), "train_samples": len(train.y),
        "validation_samples": len(validation.y), "train_digest": split_digest(train),
        "validation_digest": split_digest(validation),
    }
    transforms = {mode: vars(TargetTransform.fit(mode, train)) for mode in ("direct", "residual")}
    predictions = persistence[PREDICTED].to_numpy()
    return StudyData(reference, np.abs(predictions - validation.y), settings, transforms, predictions)


def read_completed_run(directory, study):
    experiment_id = directory.name
    required = ("config.json", "history.csv", "metrics.json", "validation_predictions.csv")
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"{experiment_id} is incomplete. Missing {', '.join(missing)}")
    try:
        config = read_json(directory / "config.json")
        metrics = read_json(directory / "metrics.json")
        if config["experiment_id"] != experiment_id or metrics["experiment_id"] != experiment_id or config["smoke"]:
            raise ValueError("Configuration and metrics must identify the same full run")
        history = read_completed_history(directory, config, metrics, len(study.reference))
        counter = history["early_stopping_counter"].iat[-1]
        stop_reason = "patience" if counter >= config["patience"] else "epoch_budget"
        epoch_times = history["epoch_seconds"]
        if (metrics["stop_reason"] != stop_reason or not np.isfinite(epoch_times).all()
                or not epoch_times.gt(0).all()
                or not np.isclose(epoch_times.sum(), metrics["training_time_seconds"], atol=1e-8, rtol=1e-9)):
            raise ValueError("Training duration or stop reason differs from the saved history")
        aligned = align_validation(study.reference, pd.read_csv(directory / "validation_predictions.csv"))
        actual = study.reference[ACTUAL].to_numpy()
        predicted = aligned[PREDICTED].to_numpy()
        scores = regression_metrics(actual, predicted)
        for field in ("mae_seconds", "rmse_seconds", "r2"):
            if not np.isclose(scores[field], metrics[field], atol=1e-9, rtol=1e-9):
                raise ValueError(f"Saved {field} differs from the aligned predictions")
        # Checkpoints are local artifacts. A checkout with only the committed tables can still be analyzed.
        checkpoint = directory / "best.pt"
        if checkpoint.is_file():
            saved = load_checkpoint(checkpoint)
            if (saved["config"] != config or saved["epoch"] != metrics["best_epoch"]
                    or saved["target_transform"] != study.transforms[config["prediction_mode"]]):
                raise ValueError("Best checkpoint differs from the configuration, best epoch, or target transform")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, UnpicklingError) as error:
        raise ValueError(f"{experiment_id}: {error}") from error
    return CompletedRun(config, {**metrics, **scores}, np.abs(predicted - actual), predicted, history)


def verify_seed42(run_dir, study, cases=EXPERIMENTS):
    anchors = {}
    shared = None
    for case in cases:
        architecture, mode = EXPERIMENTS[case]
        run = read_completed_run(run_dir / case, study)
        expected = {**study.settings, "seed": STUDY_SEEDS[0], "architecture": architecture, "prediction_mode": mode}
        differences = sorted(key for key, value in expected.items() if run.config.get(key) != value)
        if differences:
            raise ValueError(f"{case} seed 42 differs from the study settings in: {', '.join(differences)}")
        fields = {"experiment_id", "architecture", "prediction_mode", "parameter_count"}
        comparable = {key: value for key, value in run.config.items() if key not in fields}
        if shared is not None and comparable != shared:
            raise ValueError(f"{case} seed 42 differs from the other seed 42 runs in shared settings")
        if not run.config["device"].startswith("cuda:") or run.config["parameter_count"] <= 0:
            raise ValueError(f"{case} seed 42 must be a CUDA run with a positive parameter count")
        anchors[case] = run
        shared = comparable
    return anchors


def plan_seed_runs(run_dir, anchors, study):
    plan = []
    for experiment_id, (case, seed) in SEED_RUNS.items():
        directory = run_dir / experiment_id
        original = anchors[case].config
        if (directory / "metrics.json").is_file():
            saved = read_completed_run(directory, study)
            verify_seed_variant(saved.config, original, experiment_id)
            action = "skip"
        elif (directory / "latest.pt").is_file():
            if (directory / "config.json").is_file():
                verify_seed_variant(read_json(directory / "config.json"), original, experiment_id)
            action = "resume"
        else:
            if directory.exists() and any(path.name != "run.sqlite" for path in directory.iterdir()):
                raise ValueError(f"{experiment_id} has partial outputs without latest.pt. Review {directory}")
            action = "train"
        plan.append({"experiment_id": experiment_id, "architecture": original["architecture"],
                     "prediction_mode": original["prediction_mode"], "seed": seed, "device": original["device"],
                     "action": action})
    return plan


def collect_seed_runs(run_dir, anchors, study):
    incomplete = [name for name in SEED_RUNS if not (run_dir / name / "metrics.json").is_file()]
    if incomplete:
        raise ValueError(f"Complete all 18 runs before analysis. Missing or unfinished: {', '.join(incomplete)}")
    runs = dict(anchors)
    for experiment_id, (case, _) in SEED_RUNS.items():
        run = read_completed_run(run_dir / experiment_id, study)
        verify_seed_variant(run.config, anchors[case].config, experiment_id)
        runs[experiment_id] = run
    return runs


def summarize_seeds(seed_metrics, persistence_mae, extra_groups=()):
    if not np.isfinite(persistence_mae) or persistence_mae <= 0:
        raise ValueError("Percentage improvement requires positive, finite persistence MAE")
    rows = seed_metrics.assign(
        beats_persistence=seed_metrics["mae_seconds"].lt(persistence_mae),
        time_per_epoch_seconds=seed_metrics["training_time_seconds"] / seed_metrics["epochs_completed"],
    )
    summary = rows.groupby(["configuration", "architecture", "prediction_mode", "parameter_count", *extra_groups],
                           sort=False, as_index=False).agg(
        seed_count=("seed", "size"),
        mean_mae_seconds=("mae_seconds", "mean"), std_mae_seconds=("mae_seconds", "std"),
        min_mae_seconds=("mae_seconds", "min"), max_mae_seconds=("mae_seconds", "max"),
        mean_rmse_seconds=("rmse_seconds", "mean"), std_rmse_seconds=("rmse_seconds", "std"),
        mean_r2=("r2", "mean"), seeds_beating_persistence=("beats_persistence", "sum"),
        mean_training_time_seconds=("training_time_seconds", "mean"),
        mean_time_per_epoch_seconds=("time_per_epoch_seconds", "mean"),
    )
    return summary.assign(persistence_mae_seconds=persistence_mae,
                          mae_improvement_vs_persistence_pct=100 * (1 - summary["mean_mae_seconds"] / persistence_mae))


def bootstrap_race_differences(differences, count, replicates, seed):
    """Estimate paired lap-weighted differences using the same whole-race draws for every column."""
    race_count = len(count)
    if race_count < 2 or replicates < 1 or not (np.isfinite(count) & (count > 0)).all() or not np.isfinite(differences).all():
        raise ValueError("Bootstrap requires at least two races with finite scores and positive lap counts")
    totals = differences * count[:, None]
    sampled = np.random.default_rng(seed).integers(race_count, size=(replicates, race_count))
    draws = totals[sampled].sum(axis=1) / count[sampled].sum(axis=1)[:, None]
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return totals.sum(axis=0) / count.sum(), low, high


def paired_race_bootstrap(race_mae, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    count = race_mae["n_samples"].to_numpy()
    differences = race_mae[RESIDUAL_CASES].subtract(race_mae["persistence"], axis=0).to_numpy()
    mean, low, high = bootstrap_race_differences(differences, count, replicates, seed)
    return pd.DataFrame({
        "configuration": RESIDUAL_CASES, "architecture": [EXPERIMENTS[case][0] for case in RESIDUAL_CASES],
        "mean_mae_difference_seconds": mean,
        "ci95_lower_seconds": low, "ci95_upper_seconds": high,
        "n_grands_prix": len(count), "n_samples": count.sum(), "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    })


def analyze(runs, study):
    records = []
    scores = study.reference[RACE_KEY].assign(persistence=study.persistence_errors)
    for case, (architecture, mode) in EXPERIMENTS.items():
        identifiers = [case, *(name for name, (base, _) in SEED_RUNS.items() if base == case)]
        errors = []
        for name in identifiers:
            run = runs[name]
            errors.append(run.absolute_errors)
            records.append({
                "configuration": case, "experiment_id": name, "architecture": architecture, "prediction_mode": mode,
                "seed": run.config["seed"], "parameter_count": run.config["parameter_count"],
                **{field: run.metrics[field] for field in ("mae_seconds", "rmse_seconds", "r2", "n_samples",
                                                          "training_time_seconds", "epochs_completed", "best_epoch")},
            })
        scores[case] = np.mean(errors, axis=0)
    seed_metrics = pd.DataFrame(records)
    summary = summarize_seeds(seed_metrics, float(study.persistence_errors.mean()))
    races = scores.groupby(RACE_KEY, sort=True)
    race_mae = races.mean().assign(n_samples=races.size())
    bootstrap = paired_race_bootstrap(race_mae)
    by_race = race_mae.reset_index().melt(
        id_vars=[*RACE_KEY, "n_samples"], var_name="configuration", value_name="mae_seconds",
    )
    return seed_metrics, summary, bootstrap, by_race


def write_analysis(tables):
    from .seed_plots import make_figures

    seed_metrics, summary, bootstrap, by_race = tables
    results_dir = ROOT / "results" / "reproducibility"
    figure_dir = ROOT / "figures" / "reproducibility"
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=figure_dir) as directory:
        staging = Path(directory)
        make_figures(staging, seed_metrics, summary, bootstrap, by_race)
        for path in staging.iterdir():
            path.replace(figure_dir / path.name)
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("seed_metrics", "configuration_summary", "paired_race_bootstrap", "mae_by_grand_prix"), tables):
        save_frame(results_dir / f"{name}.csv", table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-seed42", action="store_true", help="Verify the six archived runs and print their MAEs")
    mode.add_argument("--plan", action="store_true", help="Print the remaining run plan as JSON without training")
    args = parser.parse_args(argv)
    try:
        study = load_study_data(PROCESSED_DIR, ROOT / "results")
        anchors = verify_seed42(RESULTS_DIR, study)
        if args.verify_seed42:
            for case, run in anchors.items():
                print(f"{case} seed 42: validation MAE {run.metrics['mae_seconds']:.6f} s")
            races = study.reference[RACE_KEY].drop_duplicates().shape[0]
            print(f"Persistence: {study.persistence_errors.mean():.6f} s on {len(study.reference):,} targets in {races} races")
        elif args.plan:
            print(json.dumps(plan_seed_runs(RESULTS_DIR, anchors, study), indent=2))
        else:
            tables = analyze(collect_seed_runs(RESULTS_DIR, anchors, study), study)
            write_analysis(tables)
            for title, table in (("Variation across seeds", tables[1]), ("Paired uncertainty across races", tables[2])):
                print(f"\n{title}\n{table.to_string(index=False, float_format=lambda value: f'{value:.6g}')}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Seed study failed: {error}\n")


if __name__ == "__main__":
    main()
