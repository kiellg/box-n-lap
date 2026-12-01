"""Validate and prepare Mendeley event-level lap data for Box N' Lap."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SPLIT_YEARS = {"train": (2022, 2023), "validation": (2024,), "test": (2025,)}
EXPECTED_RACES = {2022: 22, 2023: 21, 2024: 24, 2025: 23}
LAP_KEY = ["Year", "EventName", "Driver", "LapNumber"]
DRIVER_RACE = LAP_KEY[:-1]
SECTORS = ["Sector1Time", "Sector2Time", "Sector3Time"]
TEXT_COLUMNS = ["Driver", "Team", "Compound", "TrackStatus", "EventName", "Session"]
BOOL_COLUMNS = ["FreshTyre", "IsAccurate", "Rainfall"]
INT_COLUMNS = ["Year", "WindDirection", "IsSafetyCar", "IsVSC"]
NUMERIC_COLUMNS = [
    "LapNumber", "LapTime", *SECTORS, "TyreLife", "Stint", "PitInTime", "PitOutTime",
    "Position", "Time", "AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed",
]
MODEL_FEATURES = [
    "LapTime", "LapNumber", "Driver", "Team", "EventName", "Compound", "TyreLife",
    "Stint", "Position", "TrackStatus",
]
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
HISTORY_LENGTHS = (3, 5, 10)
PRESEASON = {"pre_season_test", "pre_season_testing", "pre_season_track_session"}
EVENT_FILENAME = re.compile(r"event=(.+)_session=R\.parquet")


def event_files(root):
    if not root.is_dir():
        raise ValueError(f"Dataset root does not exist or is not a directory: {root}")

    def raise_scan_error(error):
        raise error

    paths = []
    for directory, dirs, names in os.walk(root, onerror=raise_scan_error):
        dirs[:] = [name for name in dirs if name not in {"fastf1_cache", "paper_outputs"}]
        folder = Path(directory)
        if folder.parent.name == "datasets" and folder.name.startswith("year="):
            paths.extend(folder / name for name in names if EVENT_FILENAME.fullmatch(name))

    if not paths:
        raise ValueError(f"No datasets/year=*/event=*_session=R.parquet files found under {root}")
    return sorted(paths)


def read_event(path):
    try:
        year = int(path.parent.name.removeprefix("year="))
        if year not in EXPECTED_RACES:
            raise ValueError(f"Unsupported season {year}")

        # Let Python open the Windows path instead of passing it to Arrow's filesystem.
        with path.open("rb") as stream:
            parquet = pq.ParquetFile(stream)
            schema = parquet.schema_arrow
            checks = (
                (TEXT_COLUMNS, lambda dtype: pa.types.is_string(dtype) or pa.types.is_large_string(dtype)),
                (BOOL_COLUMNS, pa.types.is_boolean),
                (INT_COLUMNS, pa.types.is_integer),
                (NUMERIC_COLUMNS, lambda dtype: pa.types.is_integer(dtype) or pa.types.is_floating(dtype)),
            )
            for columns, accepts in checks:
                for column in columns:
                    if column not in schema.names:
                        raise ValueError(f"Missing required column {column}")
                    if not accepts(schema.field(column).type):
                        raise ValueError(f"Unexpected type for {column}: {schema.field(column).type}")
            laps = parquet.read().to_pandas()

        if laps.empty or laps[["Year", "EventName", "Session"]].isna().any().any():
            raise ValueError("Empty event or missing season, event name, or session")
        if not laps["Year"].eq(year).all() or not laps["Session"].eq("R").all():
            raise ValueError(f"Rows must belong to season {year} and session R")
        names = laps["EventName"].unique()
        if len(names) != 1:
            raise ValueError("Expected exactly one event name in the file")
        name = names[0]
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        if slug != EVENT_FILENAME.fullmatch(path.name).group(1):
            raise ValueError(f"Event name {name!r} does not match the filename")
        if slug not in PRESEASON:
            if not name.endswith(" Grand Prix"):
                raise ValueError(f"Unsupported race event {name!r}")
            laps = validate_race_laps(laps)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot use event file {path}: {error}") from error
    return laps, slug in PRESEASON


def positive_number(values):
    return (values.gt(0) & np.isfinite(values)).fillna(False)


def positive_integer(values):
    return positive_number(values) & values.mod(1).eq(0).fillna(False)


def validate_race_laps(laps):
    if laps["Driver"].isna().any() or laps["Driver"].str.strip().eq("").any():
        raise ValueError("Lap keys require populated driver abbreviations")
    if not positive_integer(laps["LapNumber"]).all():
        raise ValueError("Lap numbers must be positive whole numbers")
    duplicate = laps.duplicated(LAP_KEY, keep=False)
    if duplicate.any():
        key = tuple(laps.loc[duplicate, LAP_KEY].iloc[0])
        raise ValueError(f"Duplicate lap key {key}")

    laps = laps.sort_values(LAP_KEY, ignore_index=True)
    clock = laps["Time"]
    elapsed = laps.groupby(DRIVER_RACE, sort=False)["Time"].diff()
    if not (np.isfinite(clock) & clock.ge(0)).fillna(False).all() or elapsed.le(0).any():
        raise ValueError("Session time must be finite, nonnegative, and increasing within a driver-race")

    # Check the scale on accurate laps while retaining legitimate long or invalid race observations.
    reference = laps["IsAccurate"].eq(True) & positive_number(laps["LapTime"])
    typical_lap = laps.loc[reference, "LapTime"].median()
    if not 30 <= typical_lap <= 300:
        raise ValueError("Typical accurate lap time is outside 30 to 300 seconds")
    sector_total = laps[SECTORS].sum(axis=1, min_count=len(SECTORS))
    if (laps["LapTime"].sub(sector_total).abs().gt(0.05) & reference).any():
        raise ValueError("Accurate lap times disagree with the sum of their sectors in seconds")
    comparable = reference & laps.groupby(DRIVER_RACE, sort=False)["LapNumber"].diff().eq(1)
    clock_ratio = elapsed[comparable].div(laps.loc[comparable, "LapTime"])
    if not clock_ratio.empty and not 0.8 <= clock_ratio.median() <= 1.2:
        raise ValueError("Session clock increments disagree with lap times in seconds")
    for column in ("PitInTime", "PitOutTime"):
        timestamps = laps[column].dropna()
        if not (np.isfinite(timestamps) & timestamps.between(0, clock.max())).all():
            raise ValueError(f"{column} contains values outside the session clock range")
    return laps


def load_dataset(root, expected_races=EXPECTED_RACES):
    paths = event_files(root)
    races = []
    excluded = []
    seen = set()
    for path in paths:
        laps, preseason = read_event(path)
        year, name = laps[["Year", "EventName"]].iloc[0]
        if (year, name) in seen:
            raise ValueError(f"Duplicate event {year} {name}; keep one extracted dataset under {root}")
        seen.add((year, name))
        if preseason:
            excluded.append({"year": int(year), "event": name, "lap_records": len(laps)})
        else:
            races.append(laps)

    counts = {year: sum(laps["Year"].iat[0] == year for laps in races) for year in expected_races}
    if not races or counts != expected_races or sum(counts.values()) != len(races):
        raise ValueError(f"Incomplete or unexpected Grand Prix inventory. Expected {expected_races}, found {counts}")

    laps = pd.concat(races, ignore_index=True)
    inventory = {
        "event_files": len(paths),
        "source_lap_records": len(laps) + sum(event["lap_records"] for event in excluded),
        "excluded_preseason_events": excluded,
    }
    return laps, inventory


def flag_laps(laps):
    laps = laps.sort_values(LAP_KEY, ignore_index=True)
    missing_compound = laps["Compound"].str.strip().str.lower().isin({"", "nan", "none", "null", "<na>"})
    laps["Compound"] = laps["Compound"].mask(missing_compound)
    laps["ValidLapTime"] = positive_number(laps["LapTime"])
    laps["AccurateLap"] = laps["IsAccurate"].eq(True).fillna(False)
    laps["GreenFlagLap"] = laps["TrackStatus"].eq("1").fillna(False)
    laps["PitInLap"] = laps["PitInTime"].notna()
    laps["PitOutLap"] = laps["PitOutTime"].notna()
    laps["OpeningLap"] = laps["LapNumber"].eq(1)
    laps["DryTyre"] = laps["Compound"].isin(DRY_COMPOUNDS)
    laps["HasTyreInfo"] = (
        laps["Compound"].notna() & positive_integer(laps["TyreLife"]) & positive_integer(laps["Stint"])
    )
    eligible = (
        laps["ValidLapTime"] & laps["AccurateLap"] & laps["GreenFlagLap"] & ~laps["PitInLap"]
        & ~laps["PitOutLap"] & ~laps["OpeningLap"] & laps["DryTyre"] & laps["HasTyreInfo"]
    )
    laps["CleanPaceEligible"] = eligible
    consecutive = laps.groupby(DRIVER_RACE, sort=False)["LapNumber"].diff().eq(1)
    new_run = ~consecutive | ~eligible | ~eligible.shift(fill_value=False)
    laps["CleanHistoryLaps"] = laps.groupby(new_run.cumsum(), sort=False).cumcount().where(eligible, 0)
    return laps


def split_laps(laps):
    return {split: laps.loc[laps["Year"].isin(years)] for split, years in SPLIT_YEARS.items()}


def target_index(laps, history_length):
    """Identify benchmark targets and the exact lap range of completed history."""
    if history_length < 1:
        raise ValueError("History length must be positive")
    targets = laps.loc[laps["CleanHistoryLaps"].ge(history_length), LAP_KEY].copy()
    targets["CutoffLapNumber"] = targets["LapNumber"] - 1
    targets["HistoryStartLapNumber"] = targets["LapNumber"] - history_length
    return targets


def pace_summary(laps):
    return {
        "lap_records": len(laps),
        "races": len(laps[["Year", "EventName"]].drop_duplicates()),
        "drivers": int(laps["Driver"].nunique()),
        "timed_laps": int(laps["ValidLapTime"].sum()),
        "clean_pace_laps": int(laps["CleanPaceEligible"].sum()),
        "filter_reasons_overlapping": {
            "invalid_or_missing_lap_time": int((~laps["ValidLapTime"]).sum()),
            "inaccurate_lap": int((~laps["AccurateLap"]).sum()),
            "not_green_flag": int((~laps["GreenFlagLap"]).sum()),
            "pit_in": int(laps["PitInLap"].sum()),
            "pit_out": int(laps["PitOutLap"].sum()),
            "opening_lap": int(laps["OpeningLap"].sum()),
            "non_dry_or_missing_compound": int((~laps["DryTyre"]).sum()),
            "missing_or_invalid_tyre_info": int((~laps["HasTyreInfo"]).sum()),
        },
        "eligible_windows": {str(length): len(target_index(laps, length)) for length in HISTORY_LENGTHS},
    }


def write_summary(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / path.name
        staged.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "raw" / "mendeley")
    args = parser.parse_args(argv)

    try:
        source, inventory = load_dataset(args.dataset_root.resolve())
        canonical = flag_laps(source)
        splits = split_laps(canonical)
        summary = {
            "dataset_doi": "10.17632/djr8rnjtjp.1",
            **inventory,
            "model_input_columns": MODEL_FEATURES,
            "target_key": LAP_KEY,
            "target_column": "LapTime",
            "canonical": pace_summary(canonical),
            "splits": {name: {"years": SPLIT_YEARS[name], **pace_summary(laps)} for name, laps in splits.items()},
        }

        output_dir = ROOT / "data" / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)
        tables = {"canonical_laps": canonical, **splits}
        with TemporaryDirectory(dir=output_dir) as staging_dir:
            for name, laps in tables.items():
                laps.to_parquet(Path(staging_dir) / f"{name}.parquet", engine="pyarrow", index=False)
            for name in tables:
                filename = f"{name}.parquet"
                (Path(staging_dir) / filename).replace(output_dir / filename)
        write_summary(ROOT / "results" / "preprocessing_summary.json", summary)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")

    print(f"Excluded {len(inventory['excluded_preseason_events'])} pre-season events from {inventory['event_files']} event files")
    print(f"Saved {len(canonical):,} Grand Prix lap records to {output_dir}")
    for name, counts in summary["splits"].items():
        print(f"{name}: {counts['lap_records']:,} laps, {counts['clean_pace_laps']:,} clean, windows {counts['eligible_windows']}")


if __name__ == "__main__":
    main()
