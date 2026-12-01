import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import baseline, dataset, preprocess


def lap_rows(numbers, year=2022, event="Bahrain Grand Prix", driver="VER", team="Red Bull Racing"):
    return pd.DataFrame({
        "Year": year, "EventName": event, "Driver": driver, "Team": team, "LapNumber": numbers,
        "LapTime": np.array(numbers, dtype=float) + 80, "Compound": "MEDIUM", "TyreLife": numbers,
        "Stint": 1, "Position": np.array(numbers, dtype=float), "TrackStatus": "1", "IsAccurate": True,
        "PitInTime": np.nan, "PitOutTime": np.nan,
    })


def training_laps():
    first = lap_rows([2, 3, 4, 5, 6])
    first.loc[0, "Position"] = np.nan
    first.loc[4, "LapTime"] = 250
    second = lap_rows([2, 3, 4, 5, 6], year=2023, driver="HAM", team="Mercedes")
    second["LapTime"] += 10
    return preprocess.flag_laps(pd.concat([first, second], ignore_index=True))


class DatasetTests(unittest.TestCase):
    def test_sequence_and_next_lap_targets_align(self):
        laps = preprocess.flag_laps(lap_rows([5, 3, 4, 2, 6]))
        ordered, history, targets = dataset.build_windows(laps, 3)
        np.testing.assert_array_equal(ordered["LapNumber"].to_numpy()[history], [[2, 3, 4], [3, 4, 5]])
        self.assertEqual(ordered.loc[targets, "LapNumber"].tolist(), [5, 6])
        self.assertEqual(ordered.loc[targets, "LapTime"].tolist(), [85, 86])

    def test_sequences_do_not_cross_missing_or_ineligible_laps(self):
        rows = lap_rows([2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
        rows.loc[rows["LapNumber"].eq(9), "IsAccurate"] = False
        laps = preprocess.flag_laps(rows)
        ordered, _, targets = dataset.build_windows(laps, 3)
        self.assertEqual(ordered.loc[targets, "LapNumber"].tolist(), [5])

        laps.loc[laps["LapNumber"].eq(8), "CleanHistoryLaps"] = 3
        with self.assertRaisesRegex(ValueError, "crosses a lap gap"):
            dataset.build_windows(laps, 3)

    def test_driver_race_and_season_boundaries(self):
        groups = [lap_rows([2, 3, 4, 5]), lap_rows([6, 7], driver="HAM"),
                  lap_rows([6, 7], event="British Grand Prix"), lap_rows([6, 7], year=2023)]
        ordered, _, targets = dataset.build_windows(preprocess.flag_laps(pd.concat(groups)), 3)
        self.assertEqual(ordered.loc[targets, preprocess.LAP_KEY].values.tolist(),
                         [[2022, "Bahrain Grand Prix", "VER", 5]])

    def test_preprocessing_fits_training_histories_only(self):
        laps, history, targets = dataset.build_windows(training_laps(), 3)
        transformer, metadata = dataset.fit_preprocessing(laps, history)
        batch = dataset.encode_windows(laps, history, targets, transformer)
        self.assertEqual(metadata["fit_history_rows"], 8)
        self.assertEqual(metadata["numeric"]["LapTime"]["mean"], 88.5)
        self.assertEqual(metadata["numeric"]["Position"]["median"], 4)
        self.assertIn("TrackStatus", metadata["dropped_features"])
        self.assertNotIn("TrackStatus", metadata["feature_names"])
        lap_time_feature = metadata["numeric"]["LapTime"]
        np.testing.assert_allclose(batch.X[0, :, 0], (np.array([82, 83, 84]) - 88.5) / lap_time_feature["scale"])
        np.testing.assert_array_equal(batch.y, [85, 250, 95, 96])
        np.testing.assert_array_equal(batch.lap_time_history[0], [82, 83, 84])

        laps.loc[targets[1], ["LapTime", "Team", "Position"]] = [280, "Target only", 50]
        modified = dataset.encode_windows(laps, history, targets, transformer)
        np.testing.assert_array_equal(modified.X, batch.X)
        self.assertEqual(modified.y[1], 280)
        with self.assertRaisesRegex(ValueError, "train requires only"):
            dataset.fit_preprocessing(laps.assign(Year=2024), history)

    def test_unknown_categories_transform_without_refitting(self):
        train, history, _ = dataset.build_windows(training_laps(), 3)
        transformer, metadata = dataset.fit_preprocessing(train, history)
        unseen = preprocess.flag_laps(lap_rows([2, 3, 4, 5], year=2024, driver="NEW", team="New team"))
        validation, val_history, val_targets = dataset.build_windows(unseen, 3)
        result = dataset.encode_windows(validation, val_history, val_targets, transformer)
        encoded = [i for i, name in enumerate(metadata["feature_names"]) if name.startswith(("Team_", "Driver_"))]
        self.assertGreater(len(encoded), 0)
        np.testing.assert_array_equal(result.X[:, :, encoded], 0)
        self.assertEqual(metadata["categories"]["Driver"], ["HAM", "VER"])

    def test_lengths_can_use_identical_target_identifiers(self):
        laps = preprocess.flag_laps(lap_rows(list(range(2, 15))))
        ordered, short, short_targets = dataset.build_windows(laps, 3, 10)
        _, long, long_targets = dataset.build_windows(laps, 10)
        np.testing.assert_array_equal(short_targets, long_targets)
        np.testing.assert_array_equal(short, long[:, -3:])
        self.assertEqual(ordered.loc[short_targets, "LapNumber"].tolist(), [12, 13, 14])


class BaselineTests(unittest.TestCase):
    def test_raw_second_baselines(self):
        laps = np.array([[80.0, 85.0, 90.0], [88.0, 91.0, 94.0]])
        np.testing.assert_array_equal(baseline.predict_persistence(laps), [90, 94])
        np.testing.assert_array_equal(baseline.predict_moving_average(laps), [85, 91])

    def test_metrics(self):
        results = baseline.regression_metrics([2, 4], [3, 2])
        self.assertEqual(results["mae_seconds"], 1.5)
        self.assertAlmostEqual(results["rmse_seconds"], np.sqrt(2.5))
        self.assertEqual(results["r2"], -1.5)
        self.assertEqual(results["n_samples"], 2)

    def test_linear_regression_fits_flattened_history(self):
        train_X = np.array([[[1], [3], [2]], [[1], [6], [2]], [[1], [8], [2]], [[1], [10], [2]]], dtype=float)
        train_ids = pd.DataFrame({"Year": [2022, 2022, 2023, 2023]})
        train = dataset.SequenceSplit(train_X, 80 + 2 * train_X[:, 1, 0], train_ids, np.full((4, 3), 90.0))
        validation_X = np.array([[[1], [4], [2]], [[1], [9], [2]]], dtype=float)
        validation_ids = pd.DataFrame({"Year": [2024, 2024], "EventName": "Bahrain Grand Prix",
                                       "Driver": "VER", "LapNumber": [5, 6]})
        validation = dataset.SequenceSplit(validation_X, np.array([88.0, 98.0]), validation_ids,
                                           np.full((2, 3), 90.0))
        _, predictions, _ = baseline.evaluate_baselines(train, validation, 3)
        linear = predictions.loc[predictions["model"].eq("linear_regression")]
        np.testing.assert_allclose(linear[baseline.PREDICTED], [88, 98])

    def test_baselines_only_load_train_and_validation_and_share_targets(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            training_laps().to_parquet(directory / "train.parquet")
            validation = preprocess.flag_laps(lap_rows([2, 3, 4, 5, 6], year=2024, driver="NEW"))
            validation.to_parquet(directory / "validation.parquet")
            validation.assign(Year=2025).to_parquet(directory / "test.parquet")
            artifact_dir, metadata = dataset.prepare_sequences(directory, 3)
            self.assertEqual(json.loads((artifact_dir / "preprocessing.json").read_text(encoding="utf-8")), metadata)
            self.assertEqual(metadata["splits"]["test"]["y_shape"], [2])
            (artifact_dir / "test.npz").unlink()
            with patch.object(baseline, "load_sequence_split", wraps=dataset.load_sequence_split) as load:
                train, validation = baseline.load_baseline_splits(directory, 3, 3)
            self.assertEqual([call.args[1] for call in load.call_args_list], ["train", "validation"])
            metrics, predictions, by_race = baseline.evaluate_baselines(train, validation, 3)

        self.assertEqual(metrics["n_samples"].tolist(), [2, 2, 2])
        self.assertEqual(by_race["n_samples"].tolist(), [2, 2, 2])
        for _, model_rows in predictions.groupby("model"):
            pd.testing.assert_frame_equal(model_rows[preprocess.LAP_KEY].reset_index(drop=True), validation.target_ids)
            np.testing.assert_array_equal(model_rows[baseline.ACTUAL], validation.y)

        validation.target_ids["Year"] = 2025
        with patch.object(baseline, "LinearRegression") as regression:
            with self.assertRaisesRegex(ValueError, "validation requires only"):
                baseline.evaluate_baselines(train, validation, 3)
            regression.assert_not_called()

    def test_experiment_log_replaces_same_configuration(self):
        fields = ("experiment_id,model,sequence_length,hidden_size,learning_rate,batch_size,epochs,seed,"
                  "validation_mae,validation_rmse,validation_r2,training_time,notes\n")
        metrics = pd.DataFrame([{"model": "persistence", "sequence_length": 5, "target_history_length": 5,
                                "mae_seconds": 1.0, "rmse_seconds": 1.2, "r2": 0.99, "n_samples": 2,
                                "training_time_seconds": None, "inference_time_seconds": 0.001}])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "experiment_log.csv"
            path.write_text(fields + "previous,example,5,,,,,,,,,,retained\n", encoding="utf-8")
            baseline.update_experiment_log(path, metrics)
            baseline.update_experiment_log(path, metrics.assign(mae_seconds=1.1))
            rows = pd.read_csv(path)
        self.assertEqual(rows["experiment_id"].tolist(), ["previous", "baseline_persistence_5_targets_5"])
        self.assertEqual(rows.loc[1, "validation_mae"], 1.1)


if __name__ == "__main__":
    unittest.main()
