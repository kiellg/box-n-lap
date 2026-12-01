import csv
import io
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, PropertyMock, patch

import pandas as pd
from fastf1.exceptions import DataNotLoadedError, RateLimitExceededError

from src import collect_data


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sample_event(name):
    event = MagicMock()
    event.__getitem__.side_effect = {"EventName": name}.__getitem__
    event.get.return_value = "Sakhir"
    event.get_race.return_value.laps = pd.DataFrame({
        "LapTime": pd.to_timedelta(["88.512s", None]),
        "DriverNumber": ["1", "1"],
        "IsAccurate": [True, False],
        "PitInTime": pd.to_timedelta([None, "300s"]),
    })
    event.get_race.return_value.weather_data = pd.DataFrame({
        "Time": pd.to_timedelta(["90.125s", "30.25s"]),
        "Rainfall": [False, True],
    })
    return event


class CollectorTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.raw_dir = Path(stack.enter_context(TemporaryDirectory()))
        self.summary_path = self.raw_dir / "collection_summary.csv"
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.stderr = stack.enter_context(redirect_stderr(io.StringIO()))
        self.get_schedule = stack.enter_context(patch.object(collect_data.fastf1, "get_event_schedule"))
        self.schedule = self.get_schedule.return_value
        self.schedule.__getitem__.return_value = [0, 1, 2]

    def collect(self, *options):
        args = collect_data.parse_args(["--years", "2024", *options])
        return collect_data.collect(args, self.raw_dir)

    def test_timedelta_conversion_preserves_zero_and_missing(self):
        values = pd.Series(pd.to_timedelta(["0s", "1.125s", None, "-2s"]))
        seconds = collect_data.timedelta_seconds(values)
        self.assertEqual(seconds.dropna().tolist(), [0.0, 1.125, -2.0])
        self.assertTrue(pd.isna(seconds.iloc[2]))

    def test_output_paths(self):
        self.assertEqual(
            collect_data.output_paths(self.raw_dir, 2025, 9),
            (self.raw_dir / "2025" / "9_laps.csv", self.raw_dir / "2025" / "9_weather.csv"),
        )

    def test_load_preserves_laps_and_weather_with_missing_columns(self):
        event = sample_event("Bahrain Grand Prix")
        laps, weather = collect_data.load_race(event, 2024, 1)
        event.get_race.assert_called_once_with()
        event.get_race.return_value.load.assert_called_once_with(
            laps=True, telemetry=False, weather=True, messages=True,
        )
        self.assertEqual(tuple(laps.columns), collect_data.LAP_COLUMNS)
        self.assertEqual(tuple(weather.columns), collect_data.WEATHER_COLUMNS)
        self.assertEqual(laps["IsAccurate"].tolist(), [True, False])
        self.assertEqual(laps["Year"].tolist(), [2024, 2024])
        self.assertAlmostEqual(laps.loc[0, "LapTime"], 88.512)
        self.assertTrue(pd.isna(laps.loc[1, "LapTime"]))
        self.assertTrue(laps["Deleted"].isna().all())
        self.assertEqual(laps.loc[1, "PitInTime"], 300.0)
        self.assertEqual(weather["Time"].tolist(), [90.125, 30.25])
        self.assertTrue(weather["AirTemp"].isna().all())

    def test_race_failure_continues_and_resume_retries_only_failed_round(self):
        self.schedule.get_event_by_round.side_effect = [
            ValueError("Timing unavailable"), sample_event("Saudi Arabian Grand Prix"),
        ]
        self.assertEqual(self.collect(), 1)
        self.get_schedule.assert_called_once_with(2024, include_testing=False)
        failed, success = read_csv(self.summary_path)
        self.assertEqual(failed["Status"], "failed")
        self.assertIn("Timing unavailable", failed["ErrorMessage"])
        self.assertEqual(success["Status"], "success")

        self.schedule.get_event_by_round.reset_mock(side_effect=True)
        self.schedule.get_event_by_round.return_value = sample_event("Bahrain Grand Prix")
        self.assertEqual(self.collect(), 0)
        self.schedule.get_event_by_round.assert_called_once_with(1)
        resumed, retained = read_csv(self.summary_path)
        self.assertEqual(retained, success)
        self.assertEqual(resumed["Status"], "success")
        self.assertEqual((resumed["LapCount"], resumed["DriverCount"]), ("2", "1"))
        lap_path, weather_path = collect_data.output_paths(self.raw_dir, 2024, 1)
        self.assertEqual(read_csv(lap_path)[1]["LapTime"], "")
        self.assertEqual(read_csv(weather_path)[0]["Time"], "90.125")

        self.get_schedule.reset_mock()
        self.assertEqual(self.collect("--rounds", "1"), 0)
        self.get_schedule.assert_not_called()

    def test_force_refresh_with_unavailable_weather(self):
        event = sample_event("Bahrain Grand Prix")
        self.schedule.get_event_by_round.return_value = event
        self.assertEqual(self.collect("--rounds", "1"), 0)
        _, weather_path = collect_data.output_paths(self.raw_dir, 2024, 1)
        self.assertEqual(len(read_csv(weather_path)), 2)

        type(event.get_race.return_value).weather_data = PropertyMock(side_effect=DataNotLoadedError)
        self.assertEqual(self.collect("--rounds", "1", "--force"), 0)
        self.assertEqual(weather_path.read_text(encoding="utf-8").splitlines(), [",".join(collect_data.WEATHER_COLUMNS)])
        row, = read_csv(self.summary_path)
        self.assertEqual(row["Status"], "success")
        self.assertIn("no weather observations", row["ErrorMessage"])

    def test_failed_refresh_retains_previous_success(self):
        event = sample_event("Bahrain Grand Prix")
        self.schedule.get_event_by_round.return_value = event
        self.assertEqual(self.collect("--rounds", "1"), 0)
        lap_path, weather_path = collect_data.output_paths(self.raw_dir, 2024, 1)
        originals = [path.read_bytes() for path in (lap_path, weather_path)]

        event.get_race.return_value.load.side_effect = ValueError("Network unavailable")
        self.assertEqual(self.collect("--rounds", "1", "--force"), 1)
        self.assertEqual([path.read_bytes() for path in (lap_path, weather_path)], originals)
        row, = read_csv(self.summary_path)
        self.assertEqual(row["Status"], "success")
        self.assertIn("Network unavailable", row["ErrorMessage"])

    def test_resume_repairs_interrupted_refresh(self):
        event = sample_event("Bahrain Grand Prix")
        self.schedule.get_event_by_round.return_value = event
        self.assertEqual(self.collect("--rounds", "1"), 0)
        lap_path, weather_path = collect_data.output_paths(self.raw_dir, 2024, 1)
        event.get_race.return_value.laps["LapTime"] = pd.to_timedelta(["89s", None])
        event.get_race.return_value.weather_data["Time"] = pd.to_timedelta(["60s", "30.25s"])
        replace = Path.replace

        def interrupt_weather_replace(path, target):
            if target == weather_path:
                raise KeyboardInterrupt
            return replace(path, target)

        with patch.object(Path, "replace", interrupt_weather_replace), self.assertRaises(KeyboardInterrupt):
            self.collect("--rounds", "1", "--force")
        self.assertEqual(read_csv(self.summary_path)[0]["Status"], "in_progress")
        self.assertEqual(read_csv(weather_path)[0]["Time"], "90.125")

        self.assertEqual(self.collect("--rounds", "1"), 0)
        self.assertEqual(read_csv(self.summary_path)[0]["Status"], "success")
        self.assertEqual(read_csv(lap_path)[0]["LapTime"], "89.0")
        self.assertEqual(read_csv(weather_path)[0]["Time"], "60.0")

    def test_rate_limit_stops_further_requests(self):
        event = sample_event("Bahrain Grand Prix")
        event.get_race.return_value.load.side_effect = RateLimitExceededError("hourly limit")
        self.schedule.get_event_by_round.return_value = event
        self.assertEqual(self.collect(), 1)
        self.schedule.get_event_by_round.assert_called_once_with(1)
        self.assertIn("rate limit", self.stderr.getvalue())
        row, = read_csv(self.summary_path)
        self.assertEqual(row["Status"], "failed")
        self.assertIn("hourly limit", row["ErrorMessage"])


if __name__ == "__main__":
    unittest.main()
