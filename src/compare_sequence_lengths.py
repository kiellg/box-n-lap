"""Plan or compare the 27 recurrent runs on the ten-lap common cohort."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .baseline import ACTUAL
from .compare_seeds import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, RACE_KEY, StudyData, bootstrap_race_differences,
    read_completed_run, summarize_seeds,
)
from .dataset import PROCESSED_DIR
from .preprocess import ROOT
from .recurrent_evaluation import TargetTransform
from .sequence_length_data import (
    COHORT_LENGTH, RESULTS_DIR, SEQUENCE_RUNS, expected_run, load_common_cohort, read_cohort_persistence,
)
from .training_artifacts import read_json, save_frame


def load_study(processed_dir, baseline_dir):
    batches = load_common_cohort(processed_dir)
    full, _ = batches[COHORT_LENGTH]
    validation = full["validation"]
    reference = validation.target_ids.assign(**{ACTUAL: validation.y})
    persistence = read_cohort_persistence(baseline_dir, validation)
    transform = TargetTransform.fit("residual", full["train"])
    settings = {
        length: {
            "feature_names": metadata["feature_names"], "input_size": len(metadata["feature_names"]),
            "train_samples": len(splits["train"].y), "validation_samples": len(splits["validation"].y),
            "train_digest": metadata["splits"]["train"]["digest"],
            "validation_digest": metadata["splits"]["validation"]["digest"],
        }
        for length, (splits, metadata) in batches.items()
    }
    return StudyData(reference, persistence, settings, {"residual": vars(transform)})


def verify_run_config(experiment_id, config, study):
    expected = expected_run(experiment_id)
    expected.update(study.settings[expected["sequence_length"]])
    different = sorted(key for key, value in expected.items() if config.get(key) != value)
    if different:
        raise ValueError(f"{experiment_id} differs from the controlled design in: {', '.join(different)}")


def plan_runs(run_dir, study):
    plan = []
    for experiment_id in SEQUENCE_RUNS:
        directory = run_dir / experiment_id
        if (directory / "metrics.json").is_file():
            run = read_completed_run(directory, study)
            verify_run_config(experiment_id, run.config, study)
            action = "skip"
        elif (directory / "latest.pt").is_file():
            if (directory / "config.json").is_file():
                verify_run_config(experiment_id, read_json(directory / "config.json"), study)
            action = "resume"
        else:
            if directory.exists() and any(path.name != "run.sqlite" for path in directory.iterdir()):
                raise ValueError(f"{experiment_id} has partial outputs without latest.pt. Review {directory}")
            action = "train"
        config = expected_run(experiment_id)
        fields = ("experiment_id", "architecture", "sequence_length", "target_history_length", "seed", "device")
        plan.append({**{key: config[key] for key in fields}, "action": action})
    return plan


def collect_runs(run_dir, study):
    incomplete = [name for name in SEQUENCE_RUNS if not (run_dir / name / "metrics.json").is_file()]
    if incomplete:
        raise ValueError(f"Complete all 27 runs before analysis. Missing or unfinished: {', '.join(incomplete)}")
    runs = {}
    for experiment_id in SEQUENCE_RUNS:
        run = read_completed_run(run_dir / experiment_id, study)
        verify_run_config(experiment_id, run.config, study)
        runs[experiment_id] = run
    return runs


def paired_comparisons(race_mae, summary):
    comparisons = []
    differences = []
    for row in summary.itertuples(index=False):
        references = {"persistence": "persistence"}
        if row.sequence_length != 5:
            references["five_laps"] = f"SEQ_{row.architecture.upper()}_L5"
        for label, reference in references.items():
            comparisons.append({"configuration": row.configuration, "architecture": row.architecture,
                                "sequence_length": row.sequence_length, "comparison": label,
                                "reference_configuration": reference})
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
    for name, (architecture, length, seed) in SEQUENCE_RUNS.items():
        run = runs[name]
        case = name.rsplit("_S", 1)[0]
        errors.setdefault(case, []).append(run.absolute_errors)
        records.append({
            "configuration": case, "experiment_id": name, "architecture": architecture, "prediction_mode": "residual",
            "sequence_length": length, "seed": seed, "parameter_count": run.config["parameter_count"],
            "device_name": run.config["device_name"],
            **{key: run.metrics[key] for key in ("mae_seconds", "rmse_seconds", "r2", "n_samples",
                                                 "training_time_seconds", "epochs_completed", "best_epoch")},
        })
    seed_metrics = pd.DataFrame(records)
    if (seed_metrics["parameter_count"].le(0).any()
            or seed_metrics.groupby("architecture")["parameter_count"].nunique().ne(1).any()):
        raise ValueError("Parameter count must be positive and consistent within each architecture")
    summary = summarize_seeds(seed_metrics, float(study.persistence_errors.mean()), extra_groups=("sequence_length",))
    five = summary.loc[summary["sequence_length"].eq(5)].set_index("architecture")["mean_mae_seconds"]
    summary["mae_difference_vs_five_seconds"] = summary["mean_mae_seconds"] - summary["architecture"].map(five)

    laps = study.reference[RACE_KEY].assign(persistence=study.persistence_errors,
                                           **{key: np.mean(values, axis=0) for key, values in errors.items()})
    grouped = laps.groupby(RACE_KEY, sort=True)
    race_mae = grouped.mean().assign(n_samples=grouped.size())
    bootstrap = paired_comparisons(race_mae, summary)
    by_race = race_mae.reset_index().melt(
        id_vars=[*RACE_KEY, "n_samples"], var_name="configuration", value_name="mae_seconds",
    )
    return seed_metrics, summary, bootstrap, by_race


def write_analysis(tables, results_dir, figure_dir):
    from .sequence_length_plots import make_figures

    seed_metrics, summary, bootstrap, _ = tables
    figure_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=figure_dir) as directory:
        staging = Path(directory)
        make_figures(staging, seed_metrics, summary, bootstrap)
        for path in staging.iterdir():
            path.replace(figure_dir / path.name)
    for name, table in zip(("seed_metrics", "configuration_summary", "paired_race_bootstrap", "mae_by_grand_prix"), tables):
        save_frame(results_dir / f"{name}.csv", table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Check artifacts and print run statuses without training")
    args = parser.parse_args(argv)
    try:
        study = load_study(PROCESSED_DIR, RESULTS_DIR / "baselines")
        run_dir = RESULTS_DIR / "runs"
        if args.plan:
            print(json.dumps(plan_runs(run_dir, study), indent=2))
        else:
            tables = analyze(collect_runs(run_dir, study), study)
            write_analysis(tables, RESULTS_DIR, ROOT / "figures" / "sequence_length")
            print(tables[1].to_string(index=False, float_format=lambda value: f"{value:.6g}"))
            print(tables[2].to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Sequence-length study failed: {error}\n")


if __name__ == "__main__":
    main()
