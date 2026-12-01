"""Export historical FastF1 Grand Prix lap and weather data."""

import argparse
import csv
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import fastf1
import pandas as pd
from fastf1.exceptions import DataNotLoadedError, RateLimitExceededError


ROOT = Path(__file__).resolve().parents[1]
YEARS = (2022, 2023, 2024, 2025)
LAP_COLUMNS = (
    "Year", "RoundNumber", "EventName", "Location", "Driver", "DriverNumber",
    "Team", "LapNumber", "LapTime", "Time", "LapStartTime", "Compound",
    "TyreLife", "FreshTyre", "Stint", "Position", "TrackStatus", "PitInTime",
    "PitOutTime", "IsAccurate", "Deleted", "FastF1Generated",
)
LAP_TIME_COLUMNS = ("LapTime", "Time", "LapStartTime", "PitInTime", "PitOutTime")
WEATHER_COLUMNS = (
    "Time", "AirTemp", "TrackTemp", "Humidity", "Rainfall", "WindSpeed",
    "WindDirection", "Pressure",
)
SUMMARY_COLUMNS = (
    "Year", "RoundNumber", "EventName", "LapCount", "DriverCount", "Status",
    "ErrorMessage",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, required=True)
    parser.add_argument("--rounds", nargs="+", type=int, help="Round numbers in each selected year")
    parser.add_argument("--force", action="store_true", help="Refresh exports using the FastF1 cache")
    args = parser.parse_args(argv)
    if args.rounds and min(args.rounds) < 1:
        parser.error("--rounds requires positive Grand Prix round numbers")
    return args


def output_paths(raw_dir, year, round_number):
    year_dir = raw_dir / str(year)
    return year_dir / f"{round_number}_laps.csv", year_dir / f"{round_number}_weather.csv"


def timedelta_seconds(values):
    """Convert session timestamps or durations to seconds, retaining missing values."""
    return pd.to_timedelta(values).dt.total_seconds()


def load_race(event, year, round_number):
    session = event.get_race()
    session.load(laps=True, telemetry=False, weather=True, messages=True)

    try:
        laps = pd.DataFrame(session.laps).reindex(columns=LAP_COLUMNS)
    except DataNotLoadedError as error:
        raise RuntimeError("FastF1 did not load lap timing. Check its log for the cause.") from error
    if laps.empty:
        raise RuntimeError("FastF1 returned no lap records")

    laps["Year"] = year
    laps["RoundNumber"] = round_number
    laps["EventName"] = event["EventName"]
    laps["Location"] = event.get("Location")
    for column in LAP_TIME_COLUMNS:
        laps[column] = timedelta_seconds(laps[column])

    try:
        weather = pd.DataFrame(session.weather_data).reindex(columns=WEATHER_COLUMNS)
    except DataNotLoadedError:
        weather = pd.DataFrame(columns=WEATHER_COLUMNS)
    weather["Time"] = timedelta_seconds(weather["Time"])
    return laps, weather


def read_summary(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {
            (int(row["Year"]), int(row["RoundNumber"])): row
            for row in csv.DictReader(stream)
        }


def write_summary(path, entries):
    with TemporaryDirectory(dir=path.parent, prefix=".summary-") as staging_dir:
        staged_path = Path(staging_dir) / path.name
        with staged_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(entries[key] for key in sorted(entries))
        staged_path.replace(path)


def completed_export(entry, paths):
    return bool(
        entry and entry["Status"] == "success"
        and all(path.is_file() and path.stat().st_size > 0 for path in paths)
    )


def collect_race(schedule, year, round_number, paths, summary_path, entries, force):
    key = (year, round_number)
    previous = entries.get(key)
    completed = completed_export(previous, paths)
    if completed and not force:
        print(f"Skipped {year} round {round_number} ({previous['EventName']})")
        return True

    row = {"Year": year, "RoundNumber": round_number, "Status": "failed"}
    lap_path, weather_path = paths
    try:
        event = schedule.get_event_by_round(round_number)
        row["EventName"] = event["EventName"]
        print(f"Collecting {year} round {round_number} ({row['EventName']})", flush=True)
        laps, weather = load_race(event, year, round_number)
        lap_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=lap_path.parent, prefix=".race-") as staging_dir:
            staged_laps = Path(staging_dir) / lap_path.name
            staged_weather = Path(staging_dir) / weather_path.name
            laps.to_csv(staged_laps, index=False)
            weather.to_csv(staged_weather, index=False)

            # A stopped refresh must leave a summary row that will be retried.
            if previous and previous["Status"] == "success":
                entries[key] = {**row, "Status": "in_progress"}
                write_summary(summary_path, entries)
                completed = False
            staged_laps.replace(lap_path)
            staged_weather.replace(weather_path)
    except Exception as error:
        if completed:
            row = previous.copy()
        row["ErrorMessage"] = f"{type(error).__name__}: {error}"
        entries[key] = row
        write_summary(summary_path, entries)
        name = row.get("EventName") or "event unknown"
        print(f"Failed {year} round {round_number} ({name}): {row['ErrorMessage']}", file=sys.stderr)
        if isinstance(error, RateLimitExceededError):
            raise
        return False

    driver_count = laps["DriverNumber"].replace("", pd.NA).nunique()
    if not driver_count:
        driver_count = laps["Driver"].replace("", pd.NA).nunique()
    row.update(Status="success", LapCount=len(laps), DriverCount=driver_count)
    if weather.empty:
        row["ErrorMessage"] = "FastF1 returned no weather observations"
        print(f"Warning for {year} round {round_number}: {row['ErrorMessage']}", file=sys.stderr)
    entries[key] = row
    write_summary(summary_path, entries)
    print(f"Exported {len(laps)} lap rows and {len(weather)} weather rows for {year} round {round_number}")
    return True


def collect(args, raw_dir):
    summary_path = raw_dir / "collection_summary.csv"
    entries = read_summary(summary_path)
    if not summary_path.exists():
        write_summary(summary_path, entries)

    had_failure = False
    for year in sorted(set(args.years)):
        requested_rounds = sorted(set(args.rounds or []))
        if requested_rounds and not args.force and all(
            completed_export(entries.get((year, number)), output_paths(raw_dir, year, number))
            for number in requested_rounds
        ):
            for number in requested_rounds:
                print(f"Skipped {year} round {number} ({entries[year, number]['EventName']})")
            continue

        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
            rounds = requested_rounds or sorted({int(number) for number in schedule["RoundNumber"] if number > 0})
            if not rounds:
                raise RuntimeError("No Grand Prix rounds found")
        except RateLimitExceededError as error:
            print(f"Stopped at the {year} schedule due to FastF1's rate limit: {error}", file=sys.stderr)
            return 1
        except Exception as error:
            print(f"Failed to load the {year} schedule: {error}", file=sys.stderr)
            had_failure = True
            continue

        for round_number in rounds:
            paths = output_paths(raw_dir, year, round_number)
            try:
                success = collect_race(schedule, year, round_number, paths, summary_path, entries, args.force)
            except RateLimitExceededError:
                print("Stopped at FastF1's rate limit. Rerun later to resume.", file=sys.stderr)
                return 1
            had_failure = had_failure or not success

    return int(had_failure)


def main(argv=None):
    args = parse_args(argv)
    raw_dir = ROOT / "data" / "raw"
    cache_dir = ROOT / ".fastf1_cache"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Keep overlapping runs from writing the same exports or summary.
    with closing(sqlite3.connect(cache_dir / "collection_lock.sqlite", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            print(f"Could not acquire the collector lock: {error}", file=sys.stderr)
            return 1
        fastf1.Cache.configure(cache_dir=str(cache_dir))
        return collect(args, raw_dir)


if __name__ == "__main__":
    sys.exit(main())
