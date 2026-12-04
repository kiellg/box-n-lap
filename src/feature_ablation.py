"""Select encoded features for the controlled residual ablation study."""

import numpy as np

from models import ARCHITECTURES

from .dataset import SequenceSplit
from .hidden_size_study import COUNTS, reference_id
from .preprocess import ROOT
from .training_artifacts import PHASE5_SETTINGS, STUDY_SEEDS


FEATURE_COUNTS = {"FULL": 67, "NOTYRE": 63, "NOIDENTITY": 8, "LAPONLY": 1}
FEATURE_GROUPS = {
    "lap_time": {"names": ["LapTime"], "prefixes": []},
    "explicit_tyre": {"names": ["TyreLife"], "prefixes": ["Compound_"]},
    "identity": {"names": [], "prefixes": ["Driver_", "Team_", "EventName_"]},
}
ABLATION_RUNS = {
    f"ABL_{arch.upper()}_{features}_S{seed}": (arch, features, seed)
    for features in FEATURE_COUNTS if features != "FULL" for arch in ARCHITECTURES for seed in STUDY_SEEDS
}
RESULTS_DIR = ROOT / "results" / "feature_ablation"


def feature_selection(feature_names, feature_set):
    if feature_set not in FEATURE_COUNTS:
        raise ValueError(f"Unknown feature set {feature_set!r}")
    if (len(set(feature_names)) != len(feature_names) or len(feature_names) != FEATURE_COUNTS["FULL"]
            or not {"LapTime", "TyreLife", "Stint", "LapNumber"}.issubset(feature_names)):
        raise ValueError("Expected the unique original encoded feature names")

    def in_group(name, group):
        rule = FEATURE_GROUPS[group]
        return name in rule["names"] or name.startswith(tuple(rule["prefixes"]))

    selected = []
    removed = []
    for name in feature_names:
        keep = (feature_set == "FULL"
                or (feature_set == "NOTYRE" and not in_group(name, "explicit_tyre"))
                or (feature_set == "NOIDENTITY" and not in_group(name, "identity"))
                or (feature_set == "LAPONLY" and in_group(name, "lap_time")))
        (selected if keep else removed).append(name)
    if len(selected) != FEATURE_COUNTS[feature_set]:
        raise ValueError(f"{feature_set} selected {len(selected)} inputs, expected {FEATURE_COUNTS[feature_set]}")
    return {"feature_set": feature_set, "input_size": len(selected), "selected_features": selected,
            "removed_features": removed, "group_definitions": FEATURE_GROUPS}


def select_features(data, feature_names, selection):
    if data.X.shape[-1] != len(feature_names):
        raise ValueError("Encoded feature width differs from the preprocessing metadata")
    indices = [feature_names.index(name) for name in selection["selected_features"]]
    return SequenceSplit(np.take(data.X, indices, axis=-1), data.y, data.target_ids, data.lap_time_history)


def expected_run(experiment_id):
    if experiment_id not in ABLATION_RUNS:
        raise ValueError(f"Unknown ablation experiment ID {experiment_id!r}")
    architecture, _, seed = ABLATION_RUNS[experiment_id]
    return {**PHASE5_SETTINGS, "experiment_id": experiment_id, "architecture": architecture, "seed": seed,
            "sequence_length": 5, "target_history_length": 5, "prediction_mode": "residual", "smoke": False}


def verify_ablation_variant(config, archived, experiment_id, selection, fingerprints, parameters):
    architecture, _, seed = ABLATION_RUNS[experiment_id]
    case = reference_id(architecture, seed)
    archive_settings = {**expected_run(experiment_id), **COUNTS, "experiment_id": case, "input_size": FEATURE_COUNTS["FULL"]}
    different = sorted(key for key, value in archive_settings.items() if archived.get(key) != value)
    if different:
        raise ValueError(f"{experiment_id} requires a matching {case} archive. Check: {', '.join(different)}")
    expected = {
        **archived, "experiment_id": experiment_id, "feature_names": selection["selected_features"],
        "input_size": selection["input_size"], "feature_selection": selection, "parameter_count": parameters,
        **fingerprints, "source_feature_names": archived["feature_names"], "source_train_digest": archived["train_digest"],
        "source_validation_digest": archived["validation_digest"],
    }
    different = sorted(key for key in config.keys() | expected.keys()
                       if key not in config or key not in expected or config[key] != expected[key])
    if different:
        raise ValueError(f"{experiment_id} differs from the controlled design in: {', '.join(different)}")
