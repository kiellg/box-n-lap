"""Controlled configuration for the residual hidden-size study."""

from models import ARCHITECTURES

from .preprocess import ROOT
from .training_artifacts import EXPERIMENTS, PHASE5_SETTINGS, STUDY_SEEDS


WIDTHS = (32, 64, 128)
REFERENCE_WIDTH = 64
COUNTS = {"train_samples": 22_790, "validation_samples": 15_031}
BASE_RUNS = {architecture: case for case, (architecture, mode) in EXPERIMENTS.items() if mode == "residual"}
CAPACITY_RUNS = {
    f"CAP_{arch.upper()}_H{width}_S{seed}": (arch, width, seed)
    for width in WIDTHS if width != REFERENCE_WIDTH for arch in ARCHITECTURES for seed in STUDY_SEEDS
}
RESULTS_DIR = ROOT / "results" / "hidden_size"


def reference_id(architecture, seed):
    case = BASE_RUNS[architecture]
    return case if seed == STUDY_SEEDS[0] else f"{case}_s{seed}"


def expected_run(experiment_id):
    if experiment_id not in CAPACITY_RUNS:
        raise ValueError(f"Unknown hidden-size experiment ID {experiment_id!r}")
    architecture, width, seed = CAPACITY_RUNS[experiment_id]
    return {
        **PHASE5_SETTINGS, "experiment_id": experiment_id, "architecture": architecture, "hidden_size": width,
        "sequence_length": 5, "target_history_length": 5, "seed": seed, "prediction_mode": "residual", "smoke": False,
    }


def model_parameter_counts(input_size):
    return {
        (architecture, width): sum(p.numel() for p in model(input_size, width).parameters() if p.requires_grad)
        for architecture, model in ARCHITECTURES.items() for width in WIDTHS
    }


def verify_capacity_variant(config, archived, experiment_id, parameter_count):
    architecture, width, seed = CAPACITY_RUNS[experiment_id]
    case = reference_id(architecture, seed)
    archive_settings = {
        **expected_run(experiment_id), **COUNTS, "experiment_id": case, "hidden_size": REFERENCE_WIDTH,
    }
    differences = sorted(key for key, value in archive_settings.items() if archived.get(key) != value)
    if differences:
        raise ValueError(f"{experiment_id} requires a matching {case} archive. Check: {', '.join(differences)}")
    expected = {**archived, "experiment_id": experiment_id, "hidden_size": width, "parameter_count": parameter_count}
    differences = sorted(key for key in config.keys() | expected.keys()
                         if key not in config or key not in expected or config[key] != expected[key])
    if differences:
        raise ValueError(f"{experiment_id} differs from the controlled design in: {', '.join(differences)}")
