"""Audit completed validation runs and freeze the selected best checkpoints."""

import argparse
import json

import numpy as np
import pandas as pd

from . import compare_feature_ablation as ablation
from . import compare_hidden_sizes as capacity
from . import compare_seeds as seeds
from . import compare_sequence_lengths as lengths
from .baseline import MODELS
from .dataset import PROCESSED_DIR
from .final_manifest import (
    COHORT, MANIFEST_PATH, METADATA_PATH, MODEL_FIELDS, PRIMARY, configuration_name, restore_checkpoint,
    selection_plan, sha256, verify_manifest,
)
from .hidden_size_study import CAPACITY_RUNS, model_parameter_counts, reference_id
from .preprocess import ROOT
from .training_artifacts import EXPERIMENTS, LOG_PATH, SEED_RUNS, STUDY_SEEDS


def verify_log(runs, path):
    ledger = pd.read_csv(path)
    if ledger["experiment_id"].isna().any() or ledger["experiment_id"].str.casefold().duplicated().any():
        raise ValueError("Duplicate or missing experiment IDs in the ledger")
    ledger = ledger.set_index("experiment_id")
    if set(ledger.loc[ledger["architecture"].notna()].index) != set(runs):
        raise ValueError("Completed neural runs and neural entries in the ledger differ")
    for name, run in runs.items():
        row = ledger.loc[name]
        config_fields = ("architecture", "prediction_mode", "hidden_size", "seed", "sequence_length",
                         "target_history_length", "input_size", "parameter_count", "device")
        exact = {**{field: run.config[field] for field in config_fields},
                 **{field: run.metrics[field] for field in ("best_epoch", "epochs_completed", "stop_reason")}}
        measured = {"validation_mae": "mae_seconds", "validation_rmse": "rmse_seconds", "validation_r2": "r2",
                    "n_validation_targets": "n_samples", "training_time": "training_time_seconds",
                    "inference_time_seconds": "inference_time_seconds"}
        if (any(row[key] != value for key, value in exact.items())
                or any(not np.isclose(row[key], run.metrics[field], atol=1e-9, rtol=1e-9)
                       for key, field in measured.items())):
            raise ValueError(f"Saved ledger fields do not match the verified run {name}")


def audit():
    study, subsets = ablation.prepare_study(PROCESSED_DIR, ROOT / "results")
    anchors = seeds.verify_seed42(seeds.RESULTS_DIR, study)
    original = seeds.collect_seed_runs(seeds.RESULTS_DIR, anchors, study)
    counts = model_parameter_counts(study.settings["input_size"])
    reused = {reference_id(arch, seed): original[reference_id(arch, seed)]
              for arch in capacity.BASE_RUNS for seed in STUDY_SEEDS}
    for name, run in reused.items():
        if run.config["parameter_count"] != counts[run.config["architecture"], 64]:
            raise ValueError(f"Parameter count differs from the width-64 model for {name}")
    length_study = lengths.load_study(PROCESSED_DIR, lengths.RESULTS_DIR / "baselines")
    groups = (
        ("Architecture and seed", original, seeds.RESULTS_DIR, {*EXPERIMENTS, *SEED_RUNS}, 18),
        ("Sequence length", lengths.collect_runs(lengths.RESULTS_DIR / "runs", length_study),
         lengths.RESULTS_DIR / "runs", set(lengths.SEQUENCE_RUNS), 27),
        ("Capacity", capacity.collect_runs(capacity.RESULTS_DIR / "runs", study, reused, counts),
         capacity.RESULTS_DIR / "runs", set(CAPACITY_RUNS), 18),
        ("Feature ablation", ablation.collect_runs(ablation.RESULTS_DIR / "runs", study, reused, subsets),
         ablation.RESULTS_DIR / "runs", set(ablation.ABLATION_RUNS), 27),
    )
    completed = {}
    for label, runs, directory, ids, expected in groups:
        observed = {path.parent.name for path in directory.glob("*/metrics.json")}
        if observed != ids or len(ids) != expected or completed.keys() & ids:
            raise ValueError(f"Unexpected count or duplicate ID in {label}")
        for name in sorted(ids):
            if not (directory / name / "best.pt").is_file():
                raise ValueError(f"Missing best checkpoint for {name}")
            completed[name] = runs[name]
        print(f"{label}: {len(ids)} unique completed runs")
    verify_log(completed, LOG_PATH)
    print(f"Verified {len(completed)} unique completed neural runs against their ledger and best checkpoints.")
    print("Scoring cohorts verified as 2024 validation. The test archive was not opened by this audit.")
    return completed, study


def build_manifest(runs, study):
    preprocessing = {"path": METADATA_PATH, "sha256": sha256((ROOT / METADATA_PATH).read_bytes()),
                     "ordered_feature_names": study.settings["feature_names"]}
    rows = []
    for name, (architecture, mode, width, feature_set, _, directory) in selection_plan().items():
        checkpoint = directory / "best.pt"
        run = runs[name]
        rows.append({
            **{field: run.config[field] for field in MODEL_FIELDS},
            "configuration": configuration_name(architecture, mode, width, feature_set), "feature_set": feature_set,
            "ordered_feature_names": run.config["feature_names"], "checkpoint_path": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(checkpoint.read_bytes()), "preprocessing_sha256": preprocessing["sha256"],
            "validation_mae_seconds": run.metrics["mae_seconds"], "best_epoch": run.metrics["best_epoch"],
            "target_transform": study.transforms[mode],
        })
    baseline = pd.read_csv(ROOT / "results" / "baseline_metrics.csv")
    baseline = baseline.loc[baseline["sequence_length"].eq(5) & baseline["target_history_length"].eq(5)
                           & baseline["n_samples"].eq(COHORT["validation_targets"])]
    baselines = [{"configuration": name,
                  "validation_mae_seconds": baseline.loc[baseline["model"].eq(name), "mae_seconds"].item()}
                 for name in MODELS]
    if not np.isclose(baselines[0]["validation_mae_seconds"], study.persistence_errors.mean(), atol=1e-9, rtol=1e-9):
        raise ValueError("Persistence validation metrics differ from the archived predictions")
    manifest = {
        "schema_version": 1, "completed_validation_runs": len(runs), "cohort": COHORT,
        "seeds": list(STUDY_SEEDS), "primary_comparison": {"configuration": PRIMARY, "reference": "persistence"},
        "preprocessing": preprocessing, "train_digest": study.settings["train_digest"],
        "bootstrap": {"replicates": 10_000, "seed": 401, "unit": "Grand Prix"},
        "baselines": baselines, "models": rows,
    }
    verify_manifest(manifest, ROOT)
    for row in rows:
        restore_checkpoint(ROOT, row, manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Create the manifest after the audit succeeds")
    args = parser.parse_args(argv)
    try:
        if args.freeze and MANIFEST_PATH.exists():
            raise ValueError(f"The frozen manifest already exists at {MANIFEST_PATH}")
        runs, study = audit()
        if args.freeze:
            manifest = build_manifest(runs, study)
            with MANIFEST_PATH.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"Froze {len(manifest['models'])} checkpoints in {MANIFEST_PATH}")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f"Validation audit failed: {error}\n")


if __name__ == "__main__":
    main()
