"""Frozen configuration and artifact checks for the held-out evaluation."""

import hashlib
import io
import json
import math
import re
from pathlib import PurePosixPath

from models import ARCHITECTURES

from .baseline import MODELS
from .feature_ablation import RESULTS_DIR as ABLATION_DIR
from .feature_ablation import feature_selection
from .hidden_size_study import RESULTS_DIR as CAPACITY_DIR
from .preprocess import ROOT
from .recurrent_evaluation import TargetTransform
from .training_artifacts import EXPERIMENTS, RESULTS_DIR as ARCHIVE_DIR
from .training_artifacts import STUDY_SEEDS, load_checkpoint


MANIFEST_PATH = ROOT / "experiments" / "final_evaluation_manifest.json"
METADATA_PATH = "data/processed/sequences_5/preprocessing.json"
PRIMARY = "lstm_laponly_h64"
COHORT = {
    "sequence_length": 5, "target_history_length": 5, "train_years": [2022, 2023], "validation_year": 2024,
    "test_year": 2025, "train_targets": 22_790, "validation_targets": 15_031, "test_targets": 14_162,
}
MODEL_FIELDS = (
    "experiment_id", "architecture", "prediction_mode", "hidden_size", "seed", "sequence_length",
    "target_history_length", "input_size", "num_layers", "dropout", "batch_size", "parameter_count",
)


def selection_plan():
    plan = {}
    for case, (architecture, mode) in EXPERIMENTS.items():
        for seed in STUDY_SEEDS:
            name = case if seed == STUDY_SEEDS[0] else f"{case}_s{seed}"
            plan[name] = (architecture, mode, 64, "FULL", seed, ARCHIVE_DIR / name)
    for architecture in ARCHITECTURES:
        for seed in STUDY_SEEDS:
            name = f"ABL_{architecture.upper()}_LAPONLY_S{seed}"
            plan[name] = (architecture, "residual", 64, "LAPONLY", seed, ABLATION_DIR / "runs" / name)
    for seed in STUDY_SEEDS:
        name = f"CAP_GRU_H128_S{seed}"
        plan[name] = ("gru", "residual", 128, "FULL", seed, CAPACITY_DIR / "runs" / name)
    return plan


def configuration_name(architecture, mode, width, feature_set):
    name = feature_set.lower() if feature_set == "LAPONLY" else f"full_{mode}"
    return f"{architecture}_{name}_h{width}"


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def checked_bytes(root, relative, digest):
    rel = PurePosixPath(relative)
    target = root.joinpath(*rel.parts).resolve()
    if rel.is_absolute() or ".." in rel.parts or not target.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact must be inside the repository: {relative}")
    blob = target.read_bytes()
    if sha256(blob) != digest:
        raise ValueError(f"SHA256 mismatch for {relative}")
    return blob


def verify_manifest(manifest, root):
    """Validate the locked design and return the original training-fitted metadata."""
    if (manifest["schema_version"] != 1 or manifest["cohort"] != COHORT
            or manifest["primary_comparison"] != {"configuration": PRIMARY, "reference": "persistence"}
            or manifest["seeds"] != list(STUDY_SEEDS) or manifest["completed_validation_runs"] != 90
            or manifest["bootstrap"] != {"replicates": 10_000, "seed": 401, "unit": "Grand Prix"}
            or not is_digest(manifest["train_digest"])):
        raise ValueError("Frozen evaluation design is inconsistent")
    source = manifest["preprocessing"]
    if source["path"] != METADATA_PATH or not is_digest(source["sha256"]):
        raise ValueError("Unexpected preprocessing metadata reference")
    metadata = json.loads(checked_bytes(root, source["path"], source["sha256"]))
    features = metadata["feature_names"]
    if (metadata["sequence_length"] != 5 or metadata["target_history_length"] != 5
            or metadata["target_unit"] != "seconds" or features != source["ordered_feature_names"]):
        raise ValueError("Preprocessing metadata differs from the frozen feature order or history lengths")
    feature_selection(features, "FULL")
    for split in ("train", "validation", "test"):
        count = COHORT[f"{split}_targets"]
        if metadata["splits"][split] != {"X_shape": [count, 5, len(features)], "y_shape": [count]}:
            raise ValueError(f"Unexpected {split} dimensions in preprocessing metadata")
    baselines = manifest["baselines"]
    if (len(baselines) != len(MODELS) or {row["configuration"] for row in baselines} != set(MODELS)
            or any(not math.isfinite(row["validation_mae_seconds"]) or row["validation_mae_seconds"] < 0
                   for row in baselines)):
        raise ValueError("Frozen baseline list is incomplete or invalid")

    plan = selection_plan()
    models = manifest["models"]
    if len(models) != len(plan) or {row["experiment_id"] for row in models} != set(plan):
        raise ValueError("Manifest must contain the 30 distinct selected model checkpoints")
    transforms = {}
    for row in models:
        architecture, mode, width, feature_set, seed, directory = plan[row["experiment_id"]]
        selection = feature_selection(features, feature_set)
        expected = {
            "configuration": configuration_name(architecture, mode, width, feature_set),
            "architecture": architecture, "prediction_mode": mode, "hidden_size": width, "seed": seed,
            "feature_set": feature_set, "sequence_length": 5, "target_history_length": 5,
            "input_size": selection["input_size"], "ordered_feature_names": selection["selected_features"],
            "num_layers": 1, "dropout": 0.0, "batch_size": 128,
            "checkpoint_path": (directory / "best.pt").relative_to(ROOT).as_posix(),
            "preprocessing_sha256": source["sha256"],
        }
        if (any(row.get(key) != value for key, value in expected.items()) or not is_digest(row["checkpoint_sha256"])
                or not 1 <= row["best_epoch"] <= 100 or row["parameter_count"] <= 0
                or not math.isfinite(row["validation_mae_seconds"]) or row["validation_mae_seconds"] < 0):
            raise ValueError(f"{row['experiment_id']} differs from the frozen selection")
        transform = TargetTransform(**row["target_transform"])
        if (transform.mode != mode or not math.isfinite(transform.mean)
                or not math.isfinite(transform.scale) or transform.scale <= 0):
            raise ValueError(f"Invalid target normalization for {row['experiment_id']}")
        if mode in transforms and transform != transforms[mode]:
            raise ValueError(f"Inconsistent training target normalization for {mode}")
        transforms[mode] = transform
    return metadata


def restore_checkpoint(root, row, source):
    blob = checked_bytes(root, row["checkpoint_path"], row["checkpoint_sha256"])
    saved = load_checkpoint(io.BytesIO(blob))
    config = saved["config"]
    source_keys = ("source_train_digest", "source_feature_names") if row["feature_set"] == "LAPONLY" else (
        "train_digest", "feature_names",
    )
    if (any(config.get(key) != row[key] for key in MODEL_FIELDS)
            or config["feature_names"] != row["ordered_feature_names"]
            or config.get(source_keys[0]) != source["train_digest"]
            or config.get(source_keys[1]) != source["preprocessing"]["ordered_feature_names"]
            or config["train_samples"] != COHORT["train_targets"] or config["validation_samples"] != COHORT["validation_targets"]
            or config["smoke"] or saved["epoch"] != row["best_epoch"]
            or saved["target_transform"] != row["target_transform"]):
        raise ValueError(f"Checkpoint configuration disagrees with the manifest for {row['experiment_id']}")
    model = ARCHITECTURES[row["architecture"]](row["input_size"], row["hidden_size"], row["num_layers"], row["dropout"])
    if sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) != row["parameter_count"]:
        raise ValueError(f"Trainable parameter count mismatch for {row['experiment_id']}")
    model.load_state_dict(saved["model_state"], strict=True)
    return model.eval(), TargetTransform(**saved["target_transform"])
