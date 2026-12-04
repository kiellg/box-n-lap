"""Prepare aligned, train-fitted lap sequences from the Phase 3 Parquets."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__:
    from .preprocess import (
        DRIVER_RACE, HISTORY_LENGTHS, LAP_KEY, MODEL_FEATURES, ROOT, SPLIT_YEARS, TEXT_COLUMNS,
        positive_integer, target_index,
    )
else:
    from preprocess import (
        DRIVER_RACE, HISTORY_LENGTHS, LAP_KEY, MODEL_FEATURES, ROOT, SPLIT_YEARS, TEXT_COLUMNS,
        positive_integer, target_index,
    )


PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_SEQUENCE_LENGTH = 5
MISSING_CATEGORY = "__missing__"
SEQUENCE_COLUMNS = list(dict.fromkeys(LAP_KEY + MODEL_FEATURES + ["CleanPaceEligible", "CleanHistoryLaps"]))


@dataclass
class SequenceSplit:
    X: np.ndarray
    y: np.ndarray
    target_ids: pd.DataFrame
    lap_time_history: np.ndarray


def split_digest(data):
    """Fingerprint sequence arrays and their ordered target keys."""
    digest = hashlib.sha256()
    for array in (data.X, data.y, data.lap_time_history):
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    digest.update(pd.util.hash_pandas_object(data.target_ids, index=False).to_numpy())
    return digest.hexdigest()


def sequence_lengths(sequence_length, target_history_length=None):
    if target_history_length is None:
        target_history_length = sequence_length
    if sequence_length not in HISTORY_LENGTHS or target_history_length not in HISTORY_LENGTHS:
        raise ValueError(f"History lengths must be one of {HISTORY_LENGTHS}")
    if target_history_length < sequence_length:
        raise ValueError("Target history length must be at least the sequence length")
    return sequence_length, target_history_length


def add_sequence_arguments(parser):
    parser.add_argument("--sequence-length", type=int, choices=HISTORY_LENGTHS, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--target-history-length", type=int, choices=HISTORY_LENGTHS,
                        help="Use a longer eligibility requirement for common targets across lengths")


def sequence_directory(processed_dir, sequence_length, target_history_length):
    name = f"sequences_{sequence_length}"
    if target_history_length != sequence_length:
        name += f"_targets_{target_history_length}"
    return processed_dir / name


def check_split_years(years, split):
    if years.isna().any() or set(years.unique()) != set(SPLIT_YEARS[split]):
        raise ValueError(f"{split} requires only the seasons {SPLIT_YEARS[split]}")


def build_windows(laps, sequence_length, target_history_length=None):
    """Return sorted lap rows, ordered history positions, and target positions."""
    sequence_length, target_history_length = sequence_lengths(sequence_length, target_history_length)
    laps = laps.sort_values(LAP_KEY, ignore_index=True)
    if laps[LAP_KEY].isna().any().any() or laps.duplicated(LAP_KEY).any():
        raise ValueError("Sequence construction requires complete, unique lap keys")
    if not positive_integer(laps["LapNumber"]).all():
        raise ValueError("Sequence construction requires positive whole-number lap indices")

    targets = target_index(laps, target_history_length).index.to_numpy(dtype=np.int64)
    offsets = np.arange(target_history_length, -1, -1)
    windows = targets[:, None] - offsets
    if (windows < 0).any():
        raise ValueError("Invalid Phase 3 history length. Rerun preprocessing.")

    groups = laps.groupby(DRIVER_RACE, sort=False).ngroup().to_numpy()
    lap_numbers = laps["LapNumber"].to_numpy()
    eligible = laps["CleanPaceEligible"].fillna(False).to_numpy(dtype=bool)
    if (not (groups[windows] == groups[targets, None]).all()
            or not (lap_numbers[windows] == lap_numbers[targets, None] - offsets).all()
            or not eligible[windows].all()):
        raise ValueError("Phase 3 history crosses a lap gap, group boundary, or ineligible lap. Rerun preprocessing.")

    return laps, windows[:, -sequence_length - 1:-1], targets


def fit_preprocessing(laps, history):
    check_split_years(laps["Year"], "train")
    train = laps.iloc[np.unique(history)]
    if train.empty:
        raise ValueError("Training split has no eligible histories for this configuration")

    numeric = [name for name in MODEL_FEATURES if name not in TEXT_COLUMNS and train[name].nunique() > 1]
    categorical = [name for name in MODEL_FEATURES if name in TEXT_COLUMNS
                   and train[name].fillna(MISSING_CATEGORY).nunique() > 1]
    dropped = [name for name in MODEL_FEATURES if name not in numeric + categorical]
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ], verbose_feature_names_out=False)
    transformer.fit(train)

    metadata = {"feature_names": transformer.get_feature_names_out().tolist(), "dropped_features": dropped,
                "fit_history_rows": len(train), "numeric": {}, "categories": {}}
    if numeric:
        pipeline = transformer.named_transformers_["numeric"]
        scaler = pipeline.named_steps["standardscaler"]
        medians = pipeline.named_steps["simpleimputer"].statistics_
        metadata["numeric"] = {name: {"median": float(medians[i]), "mean": float(scaler.mean_[i]),
                                      "scale": float(scaler.scale_[i])} for i, name in enumerate(numeric)}
    if categorical:
        encoder = transformer.named_transformers_["categorical"].named_steps["onehotencoder"]
        metadata["categories"] = {name: levels.tolist() for name, levels in zip(categorical, encoder.categories_)}
    return transformer, metadata


def encode_windows(laps, history, targets, transformer):
    if not len(targets):
        raise ValueError("Split has no eligible targets for this configuration")
    rows, inverse = np.unique(history.ravel(), return_inverse=True)
    features = transformer.transform(laps.iloc[rows])
    X = features[inverse].reshape(*history.shape, features.shape[1])
    lap_times = laps["LapTime"].to_numpy(dtype=np.float64)
    target_ids = laps.loc[targets, LAP_KEY].reset_index(drop=True)
    return SequenceSplit(X, lap_times[targets], target_ids, lap_times[history])


def save_split(path, split):
    ids = split.target_ids
    np.savez_compressed(path, X=split.X, y=split.y, lap_time_history=split.lap_time_history,
                       Year=ids["Year"].to_numpy(dtype=np.int64), EventName=ids["EventName"].to_numpy(dtype=str),
                       Driver=ids["Driver"].to_numpy(dtype=str), LapNumber=ids["LapNumber"].to_numpy(dtype=np.int64))


def load_sequence_split(directory, split):
    if split not in SPLIT_YEARS:
        raise ValueError(f"Unknown sequence split {split!r}")
    with np.load(directory / f"{split}.npz", allow_pickle=False) as archive:
        ids = pd.DataFrame({column: archive[column] for column in LAP_KEY})
        X, y, history = (archive[name] for name in ("X", "y", "lap_time_history"))
    check_split_years(ids["Year"], split)
    if X.ndim != 3 or y.shape != (len(ids),) or X.shape[:2] != history.shape or X.shape[0] != len(ids):
        raise ValueError(f"Invalid {split} sequence shapes")
    if ids.isna().any().any() or ids.duplicated().any():
        raise ValueError(f"Invalid {split} target identifiers")
    return SequenceSplit(X, y, ids, history)


def prepare_sequences(processed_dir, sequence_length=DEFAULT_SEQUENCE_LENGTH, target_history_length=None):
    sequence_length, target_history_length = sequence_lengths(sequence_length, target_history_length)
    output = sequence_directory(processed_dir, sequence_length, target_history_length)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"sequence_length": sequence_length, "target_history_length": target_history_length,
                "target_unit": "seconds", "splits": {}}

    with TemporaryDirectory(dir=output) as staging_dir:
        staging = Path(staging_dir)
        for split in SPLIT_YEARS:
            frame = pd.read_parquet(processed_dir / f"{split}.parquet", columns=SEQUENCE_COLUMNS, engine="pyarrow")
            check_split_years(frame["Year"], split)
            laps, history, targets = build_windows(frame, sequence_length, target_history_length)
            if split == "train":
                transformer, fitted = fit_preprocessing(laps, history)
                metadata.update(fitted)
            batch = encode_windows(laps, history, targets, transformer)
            save_split(staging / f"{split}.npz", batch)
            metadata["splits"][split] = {"X_shape": list(batch.X.shape), "y_shape": list(batch.y.shape)}
        (staging / "preprocessing.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for filename in [*(f"{split}.npz" for split in SPLIT_YEARS), "preprocessing.json"]:
            (staging / filename).replace(output / filename)
    return output, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_sequence_arguments(parser)
    args = parser.parse_args(argv)
    try:
        directory, metadata = prepare_sequences(PROCESSED_DIR, args.sequence_length, args.target_history_length)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Sequence preparation failed: {error}\n")
    print(f"Saved sequence arrays and training preprocessing metadata to {directory}")
    for split, shapes in metadata["splits"].items():
        print(f"{split}: X {tuple(shapes['X_shape'])}, y {tuple(shapes['y_shape'])}")
    print(f"Dropped constant or uninformative inputs: {metadata['dropped_features']}")


if __name__ == "__main__":
    main()
