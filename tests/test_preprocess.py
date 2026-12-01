import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src import eda, preprocess


def sample_laps(numbers, year=2022, event="Bahrain Grand Prix", driver="VER"):
    count = len(numbers)
    return pd.DataFrame({
        "Year": year, "EventName": event, "Session": "R", "Driver": driver, "Team": "Red Bull Racing",
        "LapNumber": numbers, "LapTime": 90.0, "Sector1Time": 30.0, "Sector2Time": 30.0, "Sector3Time": 30.0,
        "Compound": "MEDIUM", "TyreLife": 4.0, "Stint": 1.0, "FreshTyre": True, "IsAccurate": True,
        "TrackStatus": "1", "PitInTime": np.nan, "PitOutTime": np.nan, "Position": 1.0,
        "Time": np.array(numbers) * 90.0 + 10, "AirTemp": 20.0, "TrackTemp": 30.0,
        "Humidity": 50.0, "Pressure": 1000.0, "Rainfall": False, "WindSpeed": 1.0,
        "WindDirection": 90, "IsSafetyCar": 0, "IsVSC": 0,
    }, index=range(count))


def write_event(root, laps):
    year, name = laps.loc[0, ["Year", "EventName"]]
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    folder = root / "nested" / "datasets" / f"year={year}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"event={slug}_session=R.parquet"
    laps.to_parquet(path, index=False)
    return path


class PreprocessTests(unittest.TestCase):
    def test_preseason_excluded_and_unrelated_parquets_ignored(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_event(root, sample_laps([1, 2, 3]))
            test_path = write_event(root, sample_laps([1, 2], event="Pre-Season Track Session"))
            (test_path.parents[1] / "f1_research_dataset_with_risk_safetycar.parquet").write_bytes(b"unused")
            laps, inventory = preprocess.load_dataset(root, expected_races={2022: 1})
        self.assertEqual(laps["EventName"].unique().tolist(), ["Bahrain Grand Prix"])
        self.assertEqual(inventory, {"event_files": 2, "source_lap_records": 5, "excluded_preseason_events": [
            {"year": 2022, "event": "Pre-Season Track Session", "lap_records": 2},
        ]})

    def test_duplicate_keys_rejected_even_if_lap_time_differs(self):
        laps = sample_laps([1, 2, 2])
        laps.loc[2, "LapTime"] = 91
        with self.assertRaisesRegex(ValueError, "Duplicate lap key"):
            preprocess.validate_race_laps(laps)

    def test_missing_values_and_nonphysical_values_are_flagged(self):
        laps = sample_laps([2, 3, 4, 5, 6])
        laps.loc[:1, "Compound"] = [" nAn ", "None"]
        laps.loc[2, ["LapTime", "TyreLife"]] = np.nan
        laps.loc[3, ["LapTime", "Stint"]] = [0, 1.5]
        laps.loc[4, "TyreLife"] = -1
        flagged = preprocess.flag_laps(laps)
        self.assertEqual(len(flagged), 5)
        self.assertTrue(flagged.loc[:1, "Compound"].isna().all())
        self.assertTrue(pd.isna(flagged.loc[2, "LapTime"]))
        self.assertEqual(flagged["ValidLapTime"].tolist(), [True, True, False, False, True])
        self.assertFalse(flagged["HasTyreInfo"].any())
        self.assertFalse(flagged["CleanPaceEligible"].any())

    def test_season_splits_keep_all_rows_and_never_overlap(self):
        laps = pd.concat([sample_laps([1, 2], year=year) for year in (2025, 2022, 2024, 2023)])
        canonical = preprocess.flag_laps(laps)
        splits = preprocess.split_laps(canonical)
        self.assertEqual({key: sorted(part["Year"].unique()) for key, part in splits.items()}, {
            "train": [2022, 2023], "validation": [2024], "test": [2025],
        })
        pd.testing.assert_frame_equal(pd.concat(splits.values()), canonical)

    def test_consecutive_windows_break_on_gaps_ineligibility_or_new_groups(self):
        first = sample_laps([10, 2, 3, 5, 6, 7, 8, 9, 11, 12])
        first.loc[first["LapNumber"].eq(8), "TrackStatus"] = "12"
        other_groups = [sample_laps([2, 3], **group) for group in (
            {"driver": "PER"}, {"event": "British Grand Prix"}, {"year": 2023},
        )]
        laps = preprocess.flag_laps(pd.concat([first, *other_groups], ignore_index=True))
        targets = preprocess.target_index(laps, 2)
        self.assertEqual(targets["LapNumber"].tolist(), [7, 11, 12])
        self.assertEqual(targets["CutoffLapNumber"].tolist(), [6, 10, 11])
        self.assertEqual(targets["HistoryStartLapNumber"].tolist(), [5, 9, 10])
        self.assertTrue(targets["Year"].eq(2022).all() and targets["Driver"].eq("VER").all())
        self.assertTrue(targets["EventName"].eq("Bahrain Grand Prix").all())

    def test_inputs_and_history_boundaries_exclude_future_fields(self):
        laps = sample_laps([2, 3, 4, 5])
        self.assertEqual(preprocess.MODEL_FEATURES, [
            "LapTime", "LapNumber", "Driver", "Team", "EventName", "Compound", "TyreLife", "Stint",
            "Position", "TrackStatus",
        ])
        targets = preprocess.target_index(preprocess.flag_laps(laps), 3)
        target = targets.iloc[0]
        self.assertEqual(targets["LapNumber"].tolist(), [5])
        self.assertEqual(target["CutoffLapNumber"], 4)
        self.assertEqual(target["HistoryStartLapNumber"], 2)
        laps.loc[3, ["LapTime", "Position", "Rainfall", "IsSafetyCar"]] = [250, 18, True, 1]
        rerun = preprocess.flag_laps(laps)
        pd.testing.assert_frame_equal(preprocess.target_index(rerun, 3), targets)
        self.assertTrue(rerun.loc[rerun["LapNumber"].le(target["CutoffLapNumber"]), "LapTime"].eq(90).all())

    def test_pit_records_and_timestamps_are_preserved(self):
        laps = sample_laps([2, 3, 4])
        laps.loc[0, "PitInTime"] = 184.5
        laps.loc[1, "PitOutTime"] = 206.25
        flagged = preprocess.flag_laps(laps)
        self.assertEqual(flagged["PitInLap"].tolist(), [True, False, False])
        self.assertEqual(flagged["PitOutLap"].tolist(), [False, True, False])
        self.assertEqual(flagged["CleanPaceEligible"].tolist(), [False, False, True])
        pd.testing.assert_frame_equal(flagged[laps.columns], laps)
        pd.testing.assert_frame_equal(preprocess.split_laps(flagged)["train"], flagged)

    def test_wrong_timing_units_fail(self):
        laps = sample_laps([2, 3, 4])
        wrong_durations = laps.copy()
        wrong_durations[["LapTime", *preprocess.SECTORS]] *= 1000
        with self.assertRaisesRegex(ValueError, "accurate lap time.*seconds"):
            preprocess.validate_race_laps(wrong_durations)
        laps["Time"] *= 1000
        with self.assertRaisesRegex(ValueError, "Session clock increments.*seconds"):
            preprocess.validate_race_laps(laps)

    def test_incomplete_and_unreadable_event_data_fail_clearly(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "No datasets/year="):
                preprocess.load_dataset(root)
            path = write_event(root, sample_laps([1, 2]))
            with self.assertRaisesRegex(ValueError, "Incomplete or unexpected Grand Prix inventory"):
                preprocess.load_dataset(root)
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Cannot use event file.*bahrain"):
                preprocess.load_dataset(root)

    def test_eda_rejects_data_outside_training_years(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.parquet"
            pd.concat([sample_laps([1], year=year) for year in (2022, 2023, 2025)]).to_parquet(path)
            with self.assertRaisesRegex(ValueError, "EDA requires.*2022 and 2023"):
                eda.load_training_laps(path)


if __name__ == "__main__":
    unittest.main()
