"""Verify, plan, and compare residual feature ablations on the original five-lap cohort."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from models import ARCHITECTURES

from .baseline import ACTUAL, load_baseline_splits
from .compare_hidden_sizes import verify_reused_runs
from .compare_seeds import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, RACE_KEY, bootstrap_race_differences, load_study_data,
    read_completed_run, summarize_seeds,
)
from .dataset import PROCESSED_DIR, split_digest
from .feature_ablation import (
    ABLATION_RUNS, FEATURE_COUNTS, RESULTS_DIR, feature_selection, select_features, verify_ablation_variant,
)
from .hidden_size_study import COUNTS, model_parameter_counts, reference_id
from .preprocess import ROOT
from .training_artifacts import RESULTS_DIR as ARCHIVE_DIR
from .training_artifacts import STUDY_SEEDS, read_json, save_frame, save_json


def prepare_study(processed_dir, baseline_dir):
    splits = load_baseline_splits(processed_dir, 5, 5)
    study = load_study_data(processed_dir, baseline_dir, splits)
    if any(study.settings[key] != value for key, value in COUNTS.items()):
        raise ValueError("Phase 7 requires the original 22,790 training and 15,031 validation targets")
    features = study.settings["feature_names"]
    subsets = {}
    for feature_set in FEATURE_COUNTS:
        selection = feature_selection(features, feature_set)
        fingerprints = {
            f"{name}_digest": split_digest(select_features(split, features, selection))
            for name, split in zip(("train", "validation"), splits)
        }
        parameters = {arch: sum(p.numel() for p in model(selection["input_size"]).parameters() if p.requires_grad)
                      for arch, model in ARCHITECTURES.items()}
        subsets[feature_set] = (selection, fingerprints, parameters)
    return study, subsets


def verify_new_run(name, config, reused, subsets):
    architecture, feature_set, seed = ABLATION_RUNS[name]
    archived = reused[reference_id(architecture, seed)].config
    selection, fingerprints, parameters = subsets[feature_set]
    verify_ablation_variant(config, archived, name, selection, fingerprints, parameters[architecture])


def plan_runs(run_dir, study, reused, subsets):
    plan = []
    for name, (architecture, _, seed) in ABLATION_RUNS.items():
        directory = run_dir / name
        if (directory / "metrics.json").is_file():
            run = read_completed_run(directory, study)
            verify_new_run(name, run.config, reused, subsets)
            action = "skip"
        elif (directory / "latest.pt").is_file():
            if (directory / "config.json").is_file():
                verify_new_run(name, read_json(directory / "config.json"), reused, subsets)
            action = "resume"
        else:
            if directory.exists() and any(path.name != "run.sqlite" for path in directory.iterdir()):
                raise ValueError(f"{name} has partial outputs without latest.pt. Review {directory}")
            action = "train"
        device = reused[reference_id(architecture, seed)].config["device"]
        plan.append({"experiment_id": name, "architecture": architecture, "seed": seed, "device": device, "action": action})
    return plan


def collect_runs(run_dir, study, reused, subsets):
    missing = [name for name in ABLATION_RUNS if not (run_dir / name / "metrics.json").is_file()]
    if missing:
        raise ValueError(f"Complete all 27 new runs before analysis. Missing or unfinished: {', '.join(missing)}")
    runs = dict(reused)
    for name in ABLATION_RUNS:
        run = read_completed_run(run_dir / name, study)
        verify_new_run(name, run.config, reused, subsets)
        runs[name] = run
    return runs


def residual_diagnostics(predicted_change, actual_change, history, metrics):
    spread = float(np.std(predicted_change, ddof=1))
    correlation = (float(np.corrcoef(predicted_change, actual_change)[0, 1])
                   if np.ptp(predicted_change) > 0 and np.ptp(actual_change) > 0 else np.nan)
    return {
        "mean_correction_seconds": np.mean(predicted_change),
        "mean_absolute_correction_seconds": np.mean(np.abs(predicted_change)),
        "std_correction_seconds": spread,
        "correlation_with_actual_change": correlation,
        "fraction_below_0_01_seconds": np.mean(np.abs(predicted_change) < 0.01),
        "best_epoch": metrics["best_epoch"], "stopping_epoch": metrics["epochs_completed"],
        "stop_reason": metrics["stop_reason"],
        "first_training_loss": history["training_loss"].iat[0], "last_training_loss": history["training_loss"].iat[-1],
        "first_validation_mae_seconds": history["validation_mae_seconds"].iat[0],
        "best_epoch_validation_mae_seconds": history.loc[history["epoch"].eq(metrics["best_epoch"]),
                                                               "validation_mae_seconds"].item(),
        "last_validation_mae_seconds": history["validation_mae_seconds"].iat[-1],
    }


def diagnose(runs, study, feature_sets):
    last = study.persistence_predictions
    actual_change = study.reference[ACTUAL].to_numpy() - last
    rows = []
    histories = []
    corrections = {}
    for feature_set in feature_sets:
        for architecture in ARCHITECTURES:
            key = f"ABL_{architecture.upper()}_{feature_set}"
            corrections[key] = []
            for seed in STUDY_SEEDS:
                name = reference_id(architecture, seed) if feature_set == "FULL" else f"{key}_S{seed}"
                run = runs[name]
                values = run.predictions - last
                corrections[key].append(values)
                labels = {"configuration": key, "experiment_id": name, "architecture": architecture,
                          "feature_set": feature_set, "seed": seed}
                rows.append({**labels, **residual_diagnostics(values, actual_change, run.history, run.metrics)})
                histories.append(run.history.assign(**labels))
    diagnostics = pd.DataFrame(rows)
    summary = diagnostics.groupby(["configuration", "architecture", "feature_set"], sort=False, as_index=False).agg(
        mean_correction_seconds=("mean_correction_seconds", "mean"),
        mean_absolute_correction_seconds=("mean_absolute_correction_seconds", "mean"),
        mean_seed_std_correction_seconds=("std_correction_seconds", "mean"),
        mean_seed_correlation_with_actual_change=("correlation_with_actual_change", "mean"),
        fraction_below_0_01_seconds=("fraction_below_0_01_seconds", "mean"),
        best_epoch_min=("best_epoch", "min"), best_epoch_median=("best_epoch", "median"),
        best_epoch_max=("best_epoch", "max"), stopping_epoch_min=("stopping_epoch", "min"),
        stopping_epoch_median=("stopping_epoch", "median"), stopping_epoch_max=("stopping_epoch", "max"),
    )
    quantiles = np.quantile(actual_change, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
    actual_summary = pd.DataFrame([{
        "n_samples": len(actual_change), "mean_seconds": actual_change.mean(),
        "mean_absolute_seconds": np.abs(actual_change).mean(), "std_seconds": actual_change.std(ddof=1),
        **{key: value for key, value in zip(("min_seconds", "p01_seconds", "p25_seconds", "median_seconds",
                                            "p75_seconds", "p99_seconds", "max_seconds"), quantiles)},
    }])
    return diagnostics, summary, pd.concat(histories, ignore_index=True), actual_summary, actual_change, corrections


def paired_comparisons(race_mae, summary):
    comparisons = []
    differences = []
    for row in summary.itertuples(index=False):
        references = ["persistence"]
        if row.feature_set != "FULL":
            references.append(f"ABL_{row.architecture.upper()}_FULL")
        for reference in references:
            comparisons.append({"configuration": row.configuration, "architecture": row.architecture,
                                "feature_set": row.feature_set, "reference_configuration": reference})
            differences.append((race_mae[row.configuration] - race_mae[reference]).to_numpy())
    counts = race_mae["n_samples"].to_numpy()
    point, lower, upper = bootstrap_race_differences(
        np.column_stack(differences), counts, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED,
    )
    return pd.DataFrame(comparisons).assign(
        mean_mae_difference_seconds=point, ci95_lower_seconds=lower, ci95_upper_seconds=upper,
        n_grands_prix=len(counts), n_samples=counts.sum(), bootstrap_replicates=BOOTSTRAP_REPLICATES,
        bootstrap_seed=BOOTSTRAP_SEED,
    )


def analyze(runs, study):
    records = []
    errors = {}
    for feature_set in FEATURE_COUNTS:
        for architecture in ARCHITECTURES:
            case = f"ABL_{architecture.upper()}_{feature_set}"
            for seed in STUDY_SEEDS:
                name = reference_id(architecture, seed) if feature_set == "FULL" else f"{case}_S{seed}"
                run = runs[name]
                errors.setdefault(case, []).append(run.absolute_errors)
                records.append({
                    "configuration": case, "experiment_id": name, "architecture": architecture, "seed": seed,
                    "feature_set": feature_set, "prediction_mode": "residual", "input_size": run.config["input_size"],
                    "parameter_count": run.config["parameter_count"], "device_name": run.config["device_name"],
                    **{key: run.metrics[key] for key in ("mae_seconds", "rmse_seconds", "r2", "n_samples",
                                                         "training_time_seconds", "epochs_completed", "best_epoch")},
                })
    seeds = pd.DataFrame(records)
    summary = summarize_seeds(seeds, float(study.persistence_errors.mean()), extra_groups=("feature_set", "input_size"))
    full = summary.loc[summary["feature_set"].eq("FULL")].set_index("architecture")["mean_mae_seconds"]
    summary["mae_difference_vs_full_seconds"] = summary["mean_mae_seconds"] - summary["architecture"].map(full)
    laps = study.reference[RACE_KEY].assign(persistence=study.persistence_errors,
                                           **{key: np.mean(values, axis=0) for key, values in errors.items()})
    grouped = laps.groupby(RACE_KEY, sort=True)
    return seeds, summary, paired_comparisons(grouped.mean().assign(n_samples=grouped.size()), summary)


def write_analysis(tables, diagnostics, subsets, results_dir, figure_dir):
    from .feature_ablation_plots import make_figures

    seeds, summary, bootstrap = tables
    diagnostic_rows, diagnostic_summary, histories, actual_summary, actual, corrections = diagnostics
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=figure_dir) as directory:
        staging = Path(directory)
        make_figures(staging, seeds, summary, bootstrap, diagnostic_summary, actual, corrections)
        for path in staging.iterdir():
            path.replace(figure_dir / path.name)
    outputs = {"seed_metrics": seeds, "configuration_summary": summary, "paired_race_bootstrap": bootstrap,
               "residual_diagnostics": diagnostic_rows, "residual_diagnostics_summary": diagnostic_summary,
               "epoch_history": histories, "actual_change_distribution": actual_summary}
    for name, table in outputs.items():
        save_frame(results_dir / f"{name}.csv", table)
    save_json(results_dir / "feature_sets.json", {name: values[0] for name, values in subsets.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print new run statuses without training")
    mode.add_argument("--diagnose-archives", action="store_true", help="Print verified full-feature diagnostics")
    args = parser.parse_args(argv)
    try:
        study, subsets = prepare_study(PROCESSED_DIR, ROOT / "results")
        reused = verify_reused_runs(ARCHIVE_DIR, study, model_parameter_counts(study.settings["input_size"]))
        run_dir = RESULTS_DIR / "runs"
        if args.plan:
            print(json.dumps(plan_runs(run_dir, study, reused, subsets), indent=2))
        elif args.diagnose_archives:
            rows, summary, _, actual, _, _ = diagnose(reused, study, ("FULL",))
            print("Verified input sizes:", {name: values[0]["input_size"] for name, values in subsets.items()})
            for table in (summary, rows, actual):
                print(table.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
        else:
            runs = collect_runs(run_dir, study, reused, subsets)
            tables = analyze(runs, study)
            diagnostics = diagnose(runs, study, FEATURE_COUNTS)
            write_analysis(tables, diagnostics, subsets, RESULTS_DIR, ROOT / "figures" / "feature_ablation")
            print(tables[1].to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Feature ablation failed: {error}\n")


if __name__ == "__main__":
    main()
