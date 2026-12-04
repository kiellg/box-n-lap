"""Prepare the Phase 6B train and validation cohort and its reference baselines."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .baseline import ACTUAL, PREDICTED, evaluate_baselines
from .dataset import (
    PROCESSED_DIR, SEQUENCE_COLUMNS, SequenceSplit, build_windows, check_split_years, encode_windows,
    fit_preprocessing, load_sequence_split, save_split, sequence_directory, split_digest,
)
from .preprocess import HISTORY_LENGTHS, ROOT
from .recurrent_evaluation import align_validation
from .training_artifacts import PHASE5_SETTINGS, STUDY_SEEDS, read_json, save_json


COHORT_LENGTH = 10
COUNTS = {"train": 13_399, "validation": 10_127}
ARCHITECTURES = ("rnn", "lstm", "gru")
SEQUENCE_RUNS = {
    f"SEQ_{architecture.upper()}_L{length}_S{seed}": (architecture, length, seed)
    for length in HISTORY_LENGTHS for architecture in ARCHITECTURES for seed in STUDY_SEEDS
}
RESULTS_DIR = ROOT / "results" / "sequence_length"


def expected_run(experiment_id):
    if experiment_id not in SEQUENCE_RUNS:
        raise ValueError(f"Unknown sequence-length experiment ID {experiment_id!r}")
    architecture, length, seed = SEQUENCE_RUNS[experiment_id]
    return {
        **PHASE5_SETTINGS, "experiment_id": experiment_id, "architecture": architecture,
        "sequence_length": length, "target_history_length": COHORT_LENGTH, "seed": seed,
        "prediction_mode": "residual", "device": "cuda:0", "smoke": False,
    }


def slice_history(data, length):
    return SequenceSplit(data.X[:, -length:, :], data.y, data.target_ids, data.lap_time_history[:, -length:])


def prepare_common_sequences(processed_dir):
    output = processed_dir / "sequence_length"
    if not output.exists():
        full = {}
        for split, count in COUNTS.items():
            frame = pd.read_parquet(processed_dir / f"{split}.parquet", columns=SEQUENCE_COLUMNS, engine="pyarrow")
            check_split_years(frame["Year"], split)
            laps, history, targets = build_windows(frame, COHORT_LENGTH)
            if len(targets) != count:
                raise ValueError(f"Expected {count:,} {split} targets, found {len(targets):,}")
            if split == "train":
                transformer, fitted = fit_preprocessing(laps, history)
            data = encode_windows(laps, history, targets, transformer)
            # Match the integer key representation used by the sequence archive.
            data.target_ids = data.target_ids.astype({"Year": np.int64, "LapNumber": np.int64})
            full[split] = data

        with TemporaryDirectory(dir=processed_dir) as temporary:
            staging = Path(temporary) / output.name
            for length in HISTORY_LENGTHS:
                directory = sequence_directory(staging, length, COHORT_LENGTH)
                directory.mkdir(parents=True)
                metadata = {
                    **fitted, "sequence_length": length, "target_history_length": COHORT_LENGTH,
                    "fitted_history_length": COHORT_LENGTH, "target_unit": "seconds", "splits": {},
                }
                for split, data in full.items():
                    short = slice_history(data, length)
                    save_split(directory / f"{split}.npz", short)
                    metadata["splits"][split] = {
                        "X_shape": list(short.X.shape), "y_shape": list(short.y.shape), "digest": split_digest(short),
                    }
                save_json(directory / "preprocessing.json", metadata)
            batches = load_common_cohort(Path(temporary))
            staging.rename(output)
            return batches
    return load_common_cohort(processed_dir)


def load_common_length(processed_dir, length):
    """Open only a Phase 6B train/validation pair and verify its stored fingerprints."""
    directory = sequence_directory(processed_dir / "sequence_length", length, COHORT_LENGTH)
    metadata = read_json(directory / "preprocessing.json")
    if (metadata["sequence_length"] != length or metadata["target_history_length"] != COHORT_LENGTH
            or metadata["fitted_history_length"] != COHORT_LENGTH or metadata["target_unit"] != "seconds"
            or set(metadata["splits"]) != set(COUNTS) or not metadata["feature_names"]):
        raise ValueError(f"Invalid common-cohort metadata in {directory}")
    splits = {}
    for split, count in COUNTS.items():
        data = load_sequence_split(directory, split)
        expected = metadata["splits"][split]
        if (data.X.shape != (count, length, len(metadata["feature_names"]))
                or list(data.X.shape) != expected["X_shape"] or list(data.y.shape) != expected["y_shape"]
                or split_digest(data) != expected["digest"]):
            raise ValueError(f"{split} arrays differ from the common-cohort metadata for length {length}")
        splits[split] = data
    return splits, metadata


def load_common_cohort(processed_dir):
    batches = {length: load_common_length(processed_dir, length) for length in HISTORY_LENGTHS}
    full, full_metadata = batches[COHORT_LENGTH]
    for length, (splits, metadata) in batches.items():
        if length == COHORT_LENGTH:
            continue
        for field in full_metadata.keys() | metadata.keys():
            if field not in {"sequence_length", "splits"} and metadata.get(field) != full_metadata.get(field):
                raise ValueError(f"Length {length} differs from the common feature transformation in {field}")
        for split, data in splits.items():
            expected = slice_history(full[split], length)
            if (not data.target_ids.equals(expected.target_ids) or not np.array_equal(data.y, expected.y)
                    or not np.array_equal(data.lap_time_history, expected.lap_time_history)
                    or not np.array_equal(data.X, expected.X)):
                raise ValueError(f"{split} at length {length} is not aligned with the ten-lap sequences")
    return batches


def read_cohort_persistence(baseline_dir, validation):
    reference = validation.target_ids.assign(**{ACTUAL: validation.y})
    baseline = pd.read_csv(baseline_dir / "validation_predictions.csv")
    rows = baseline.loc[baseline["model"].eq("persistence")]
    if set(rows["sequence_length"]) != set(HISTORY_LENGTHS) or set(rows["target_history_length"]) != {COHORT_LENGTH}:
        raise ValueError("The common-cohort persistence file must contain all three history lengths")
    expected = validation.lap_time_history[:, -1]
    previous = None
    for length, group in rows.groupby("sequence_length"):
        aligned = align_validation(reference, group)
        predicted = aligned[PREDICTED].to_numpy()
        if not np.allclose(predicted, expected, atol=1e-9, rtol=0):
            raise ValueError(f"Persistence at length {length} differs from the common last-lap prediction")
        if previous is not None and not np.array_equal(predicted, previous):
            raise ValueError("Stored persistence predictions differ between history lengths")
        previous = predicted
    return np.abs(expected - validation.y)


def prepare_cohort_baselines(batches, directory):
    validation = batches[COHORT_LENGTH][0]["validation"]
    if not directory.exists():
        tables = []
        for length, (splits, _) in batches.items():
            tables.append(evaluate_baselines(splits["train"], splits["validation"], length, COHORT_LENGTH))
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as temporary:
            staging = Path(temporary) / directory.name
            staging.mkdir()
            names = ("metrics.csv", "validation_predictions.csv", "mae_by_grand_prix.csv")
            for name, frames in zip(names, zip(*tables)):
                pd.concat(frames, ignore_index=True).to_csv(staging / name, index=False)
            read_cohort_persistence(staging, validation)
            staging.rename(directory)
    read_cohort_persistence(directory, validation)
    return pd.read_csv(directory / "metrics.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        batches = prepare_common_sequences(PROCESSED_DIR)
        metrics = prepare_cohort_baselines(batches, RESULTS_DIR / "baselines")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Sequence-length preparation failed: {error}\n")
    for length, (splits, metadata) in batches.items():
        print(f"Length {length}: {len(splits['train'].y):,} training, {len(splits['validation'].y):,} validation, "
              f"{len(metadata['feature_names'])} features")
    print(metrics[["model", "sequence_length", "mae_seconds", "rmse_seconds", "r2"]].to_string(index=False))
    print(f"Baseline outputs: {RESULTS_DIR / 'baselines'}")


if __name__ == "__main__":
    main()
