"""Verify reused runs and compare recurrent capacity on the original five-lap cohort."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .compare_seeds import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, RACE_KEY, bootstrap_race_differences, load_study_data,
    read_completed_run, summarize_seeds, verify_seed42,
)
from .dataset import PROCESSED_DIR
from .hidden_size_study import (
    BASE_RUNS, CAPACITY_RUNS, COUNTS, REFERENCE_WIDTH, RESULTS_DIR, WIDTHS, model_parameter_counts,
    reference_id, verify_capacity_variant,
)
from .preprocess import ROOT
from .training_artifacts import RESULTS_DIR as ARCHIVE_DIR
from .training_artifacts import STUDY_SEEDS, read_json, save_frame, verify_seed_variant


def load_capacity_cohort(processed_dir, baseline_dir):
    study = load_study_data(processed_dir, baseline_dir)
    if any(study.settings[key] != value for key, value in COUNTS.items()):
        raise ValueError("Phase 6C requires the original 22,790 training and 15,031 validation targets")
    return study


def verify_reused_runs(archive_dir, study, parameter_counts):
    anchors = verify_seed42(archive_dir, study, BASE_RUNS.values())
    reused = dict(anchors)
    for architecture, case in BASE_RUNS.items():
        for seed in STUDY_SEEDS[1:]:
            name = reference_id(architecture, seed)
            run = read_completed_run(archive_dir / name, study)
            verify_seed_variant(run.config, anchors[case].config, name)
            reused[name] = run
    for name, run in reused.items():
        if run.config["parameter_count"] != parameter_counts[run.config["architecture"], REFERENCE_WIDTH]:
            raise ValueError(f"{name} parameter count differs from the instantiated width-64 model")
    return reused


def verify_new_run(name, config, reused, parameter_counts):
    architecture, width, seed = CAPACITY_RUNS[name]
    archived = reused[reference_id(architecture, seed)].config
    verify_capacity_variant(config, archived, name, parameter_counts[architecture, width])


def plan_runs(run_dir, study, reused, parameter_counts):
    plan = []
    for name, (architecture, width, seed) in CAPACITY_RUNS.items():
        directory = run_dir / name
        if (directory / "metrics.json").is_file():
            run = read_completed_run(directory, study)
            verify_new_run(name, run.config, reused, parameter_counts)
            action = "skip"
        elif (directory / "latest.pt").is_file():
            if (directory / "config.json").is_file():
                verify_new_run(name, read_json(directory / "config.json"), reused, parameter_counts)
            action = "resume"
        else:
            if directory.exists() and any(path.name != "run.sqlite" for path in directory.iterdir()):
                raise ValueError(f"{name} has partial outputs without latest.pt. Review {directory}")
            action = "train"
        archived = reused[reference_id(architecture, seed)].config
        plan.append({"experiment_id": name, "architecture": architecture, "hidden_size": width,
                     "seed": seed, "device": archived["device"], "action": action})
    return plan


def collect_runs(run_dir, study, reused, parameter_counts):
    missing = [name for name in CAPACITY_RUNS if not (run_dir / name / "metrics.json").is_file()]
    if missing:
        raise ValueError(f"Complete all 18 new runs before analysis. Missing or unfinished: {', '.join(missing)}")
    runs = dict(reused)
    for name in CAPACITY_RUNS:
        run = read_completed_run(run_dir / name, study)
        verify_new_run(name, run.config, reused, parameter_counts)
        runs[name] = run
    return runs


def pareto_frontier(summary):
    """Mark configurations with no other configuration at least as good on both objectives."""
    costs = summary[["parameter_count", "mean_mae_seconds"]].to_numpy()
    dominates = (costs[:, None] <= costs).all(axis=2) & (costs[:, None] < costs).any(axis=2)
    return ~dominates.any(axis=0)


def paired_comparisons(race_mae, summary):
    comparisons = []
    differences = []
    for row in summary.loc[summary["hidden_size"].ne(REFERENCE_WIDTH)].itertuples(index=False):
        reference = f"CAP_{row.architecture.upper()}_H{REFERENCE_WIDTH}"
        comparisons.append({"configuration": row.configuration, "architecture": row.architecture,
                            "hidden_size": row.hidden_size, "reference_configuration": reference})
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
    for width in WIDTHS:
        for architecture in BASE_RUNS:
            configuration = f"CAP_{architecture.upper()}_H{width}"
            for seed in STUDY_SEEDS:
                reused = width == REFERENCE_WIDTH
                name = reference_id(architecture, seed) if reused else f"{configuration}_S{seed}"
                run = runs[name]
                errors.setdefault(configuration, []).append(run.absolute_errors)
                records.append({
                    "configuration": configuration, "experiment_id": name, "architecture": architecture,
                    "prediction_mode": "residual", "hidden_size": width, "seed": seed, "reused_phase_6a": reused,
                    "parameter_count": run.config["parameter_count"], "device_name": run.config["device_name"],
                    **{key: run.metrics[key] for key in ("mae_seconds", "rmse_seconds", "r2", "n_samples",
                                                         "training_time_seconds", "epochs_completed", "best_epoch")},
                })
    seed_metrics = pd.DataFrame(records)
    summary = summarize_seeds(seed_metrics, float(study.persistence_errors.mean()), extra_groups=("hidden_size",))
    reference = summary.loc[summary["hidden_size"].eq(REFERENCE_WIDTH)].set_index("architecture")["mean_mae_seconds"]
    summary["mae_difference_vs_width64_seconds"] = summary["mean_mae_seconds"] - summary["architecture"].map(reference)
    summary["pareto_frontier"] = pareto_frontier(summary)

    laps = study.reference[RACE_KEY].assign(**{key: np.mean(values, axis=0) for key, values in errors.items()})
    grouped = laps.groupby(RACE_KEY, sort=True)
    bootstrap = paired_comparisons(grouped.mean().assign(n_samples=grouped.size()), summary)
    frontier = summary.loc[summary["pareto_frontier"]].sort_values(["parameter_count", "mean_mae_seconds"])
    return seed_metrics, summary, bootstrap, frontier


def write_analysis(tables, results_dir, figure_dir):
    from .hidden_size_plots import make_figures

    seed_metrics, summary, bootstrap, _ = tables
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=figure_dir) as directory:
        staging = Path(directory)
        make_figures(staging, seed_metrics, summary, bootstrap)
        for path in staging.iterdir():
            path.replace(figure_dir / path.name)
    for name, table in zip(("seed_metrics", "configuration_summary", "paired_race_bootstrap", "pareto_frontier"), tables):
        save_frame(results_dir / f"{name}.csv", table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-reuse", action="store_true", help="Verify and list the nine original width-64 runs")
    mode.add_argument("--plan", action="store_true", help="Print the new run statuses without training")
    args = parser.parse_args(argv)
    try:
        study = load_capacity_cohort(PROCESSED_DIR, ROOT / "results")
        counts = model_parameter_counts(study.settings["input_size"])
        reused = verify_reused_runs(ARCHIVE_DIR, study, counts)
        run_dir = RESULTS_DIR / "runs"
        if args.verify_reuse:
            for name, run in reused.items():
                print(f"{name}: {run.config['parameter_count']:,} parameters, MAE {run.metrics['mae_seconds']:.6f} s")
            print(f"Persistence MAE: {study.persistence_errors.mean():.6f} s on {len(study.reference):,} targets")
        elif args.plan:
            print(json.dumps(plan_runs(run_dir, study, reused, counts), indent=2))
        else:
            tables = analyze(collect_runs(run_dir, study, reused, counts), study)
            write_analysis(tables, RESULTS_DIR, ROOT / "figures" / "hidden_size")
            print(tables[1].to_string(index=False, float_format=lambda value: f"{value:.6g}"))
            print(tables[2].to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Hidden-size study failed: {error}\n")


if __name__ == "__main__":
    main()
