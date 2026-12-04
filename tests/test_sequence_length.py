import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src import baseline, preprocess, sequence_length_data as data, train
from src.compare_seeds import CompletedRun, StudyData
from src.compare_sequence_lengths import analyze, collect_runs, load_study, plan_runs
from src.recurrent_evaluation import TargetTransform
from src.sequence_length_plots import make_figures
from src.training_artifacts import PHASE5_SETTINGS, STUDY_SEEDS, save_json


def fixture_laps(year, event):
    laps = np.arange(2, 17, dtype=float)
    frame = pd.DataFrame({
        "Year": year, "EventName": event, "Driver": "VER", "Team": "Red Bull Racing",
        "LapNumber": laps, "LapTime": 78 + laps + (laps % 3) / 10, "Compound": "MEDIUM",
        "TyreLife": laps, "Stint": 1, "Position": laps, "TrackStatus": "1", "IsAccurate": True,
        "PitInTime": np.nan, "PitOutTime": np.nan,
    })
    if year == 2024:
        frame["LapTime"] += 12
    return preprocess.flag_laps(frame)


class CommonCohortTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        settings = patch.object(data, "COUNTS", {"train": 10, "validation": 10})
        settings.start()
        self.addCleanup(settings.stop)
        pd.concat([fixture_laps(2022, "Bahrain Grand Prix"), fixture_laps(2023, "British Grand Prix")]).to_parquet(
            self.root / "train.parquet", index=False,
        )
        pd.concat([fixture_laps(2024, "Bahrain Grand Prix"), fixture_laps(2024, "British Grand Prix")]).to_parquet(
            self.root / "validation.parquet", index=False,
        )

    def test_preparation_fits_once_and_uses_only_ten_lap_training_histories(self):
        with patch.object(data, "fit_preprocessing", wraps=data.fit_preprocessing) as fit:
            batches = data.prepare_common_sequences(self.root)
        fit.assert_called_once()
        longest, fitted = batches[10]
        self.assertEqual(fitted["fit_history_rows"], 28)
        training_history_laps = np.arange(2, 16, dtype=float)
        self.assertAlmostEqual(fitted["numeric"]["LapTime"]["mean"],
                               (78 + training_history_laps + (training_history_laps % 3) / 10).mean())
        for length, (splits, metadata) in batches.items():
            with self.subTest(length=length):
                for field in ("numeric", "categories", "feature_names", "fit_history_rows", "dropped_features"):
                    self.assertEqual(metadata[field], fitted[field])
                for name in ("train", "validation"):
                    short, full = splits[name], longest[name]
                    np.testing.assert_array_equal(short.X, full.X[:, -length:, :])
                    np.testing.assert_array_equal(short.lap_time_history, full.lap_time_history[:, -length:])
                    pd.testing.assert_frame_equal(short.target_ids, full.target_ids)
                    self.assertEqual(short.target_ids["LapNumber"].tolist(), list(range(12, 17)) * 2)
                    np.testing.assert_array_equal(short.y, full.y)
                full_transform = TargetTransform.fit("residual", longest["train"])
                selected = TargetTransform.fit("residual", splits["train"])
                self.assertEqual(selected, full_transform)
                np.testing.assert_array_equal(selected.encode(splits["validation"]),
                                              full_transform.encode(longest["validation"]))

    def test_prepares_and_loads_only_train_and_validation_including_training_cli(self):
        (self.root / "test.parquet").write_text("This file must stay unopened.", encoding="utf-8")
        with patch.object(data.pd, "read_parquet", wraps=pd.read_parquet) as read:
            data.prepare_common_sequences(self.root)
        self.assertEqual([call.args[0].name for call in read.call_args_list], ["train.parquet", "validation.parquet"])
        self.assertEqual(list((self.root / "sequence_length").rglob("test.npz")), [])
        with (patch.object(data, "load_sequence_split", wraps=data.load_sequence_split) as load,
              patch.object(train, "PROCESSED_DIR", self.root), patch.object(train, "run_experiment") as fit):
            train.main(["--experiment-id", "SEQ_GRU_L3_S42", "--architecture", "gru", "--sequence-length", "3",
                        "--target-history-length", "10", "--prediction-mode", "residual", "--device", "cuda:0"])
        self.assertEqual([call.args[1] for call in load.call_args_list], ["train", "validation"])
        args = fit.call_args.args
        self.assertEqual(args[1].X.shape[1], 3)
        self.assertEqual(args[4], data.RESULTS_DIR / "runs" / "SEQ_GRU_L3_S42")

    def test_recalculated_persistence_matches_every_length_and_baselines_use_requested_history(self):
        batches = data.prepare_common_sequences(self.root)
        directory = self.root / "baselines"
        metrics = data.prepare_cohort_baselines(batches, directory)
        self.assertEqual(len(metrics), 9)
        rows = pd.read_csv(directory / "validation_predictions.csv")
        validation = batches[10][0]["validation"]
        for length, (splits, _) in batches.items():
            part = rows.loc[rows["sequence_length"].eq(length)]
            persistence = part.loc[part["model"].eq("persistence"), baseline.PREDICTED].to_numpy()
            np.testing.assert_allclose(persistence, validation.lap_time_history[:, -1], rtol=0, atol=1e-12)
            moving_average = part.loc[part["model"].eq("moving_average"), baseline.PREDICTED].to_numpy()
            np.testing.assert_allclose(moving_average, splits["validation"].lap_time_history.mean(axis=1))
        study = load_study(self.root, directory)
        np.testing.assert_array_equal(study.persistence_errors, np.abs(validation.y - validation.lap_time_history[:, -1]))

    def test_metadata_mismatch_prevents_a_mixed_cohort(self):
        data.prepare_common_sequences(self.root)
        path = self.root / "sequence_length" / "sequences_3_targets_10" / "preprocessing.json"
        metadata = data.read_json(path)
        metadata["fit_history_rows"] += 1
        save_json(path, metadata)
        with self.assertRaisesRegex(ValueError, "differs from the common feature transformation"):
            data.load_common_cohort(self.root)


class SequenceComparisonTests(unittest.TestCase):
    def test_experiment_ids_are_unique_and_bound_to_the_phase5_settings(self):
        self.assertEqual(len(data.SEQUENCE_RUNS), 27)
        self.assertEqual(set(data.SEQUENCE_RUNS.values()), {
            (arch, length, seed) for arch in data.ARCHITECTURES for length in preprocess.HISTORY_LENGTHS
            for seed in STUDY_SEEDS
        })
        for name, (arch, length, seed) in data.SEQUENCE_RUNS.items():
            config = train.TrainConfig(name, arch, "residual", length, 10, seed=seed, device="cuda:0")
            self.assertEqual(config.validate(), (length, 10))
            for key in PHASE5_SETTINGS.keys() & vars(config).keys():
                self.assertEqual(getattr(config, key), PHASE5_SETTINGS[key])
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            train.TrainConfig("SEQ_RNN_L3_S123", "rnn", "residual", 3, 10, seed=123, hidden_size=32).validate()
        with self.assertRaisesRegex(ValueError, "target_history_length"):
            train.TrainConfig("SEQ_RNN_L3_S123", "rnn", "residual", 3, seed=123).validate()

    def test_plan_skips_verified_runs_resumes_partial_and_requires_all_for_analysis(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            study = StudyData(pd.DataFrame(), np.array([]), {3: {}}, {})
            completed = root / "SEQ_RNN_L3_S42"
            completed.mkdir()
            (completed / "metrics.json").touch()
            partial = root / "SEQ_RNN_L3_S123"
            partial.mkdir()
            (partial / "latest.pt").touch()
            with patch("src.compare_sequence_lengths.read_completed_run",
                       return_value=CompletedRun(data.expected_run(completed.name), {}, np.array([]))) as read:
                statuses = {row["experiment_id"]: row["action"] for row in plan_runs(root, study)}
            read.assert_called_once()
            self.assertEqual(statuses[completed.name], "skip")
            self.assertEqual(statuses[partial.name], "resume")
            self.assertEqual(sum(action == "train" for action in statuses.values()), 25)
            with self.assertRaisesRegex(ValueError, "Missing or unfinished: SEQ_RNN_L3_S123"):
                collect_runs(root, study)

    def test_comparison_metrics_bootstrap_contrasts_and_figures(self):
        actual = np.array([90.0, 91.0, 92.0, 93.0])
        reference = pd.DataFrame({"Year": 2024, "EventName": ["A", "A", "A", "B"], baseline.ACTUAL: actual})
        study = StudyData(reference, np.ones(4), {}, {})
        runs = {}
        for name, (arch, length, seed) in data.SEQUENCE_RUNS.items():
            shift = {3: 0.6, 5: 0.8, 10: 1.0}[length] + STUDY_SEEDS.index(seed) / 10
            predicted = actual + shift
            config = {"parameter_count": {"rnn": 8577, "lstm": 34113, "gru": 25601}[arch], "device_name": "Fixture"}
            metrics = {**baseline.regression_metrics(actual, predicted), "training_time_seconds": 8.0,
                       "epochs_completed": 4, "best_epoch": 2}
            runs[name] = CompletedRun(config, metrics, np.abs(predicted - actual))
        metrics, summary, bootstrap, by_race = analyze(runs, study)
        self.assertEqual((len(metrics), len(summary), len(bootstrap), len(by_race)), (27, 9, 15, 20))
        result = summary.set_index("configuration").loc["SEQ_RNN_L3"]
        for key, expected in {"mean_mae_seconds": 0.7, "mean_rmse_seconds": 0.7, "std_mae_seconds": 0.1,
                              "mean_time_per_epoch_seconds": 2.0, "mae_improvement_vs_persistence_pct": 30.0,
                              "mae_difference_vs_five_seconds": -0.2}.items():
            self.assertAlmostEqual(result[key], expected)
        intervals = bootstrap.set_index(["configuration", "comparison"])
        for key, expected in ((("SEQ_RNN_L3", "persistence"), -0.3), (("SEQ_RNN_L3", "five_laps"), -0.2),
                              (("SEQ_LSTM_L10", "five_laps"), 0.2)):
            np.testing.assert_allclose(intervals.loc[key, ["mean_mae_difference_seconds",
                                                          "ci95_lower_seconds", "ci95_upper_seconds"]]
                                       .to_numpy(dtype=float), expected)
        rendered = []

        def draw(figure, path, dpi):
            self.assertEqual(dpi, 300)
            figure.canvas.draw()
            rendered.append(path.name)

        with TemporaryDirectory() as temporary, patch.object(Figure, "savefig", autospec=True, side_effect=draw):
            make_figures(Path(temporary), metrics, summary, bootstrap)
            self.assertEqual(len(set(rendered)), 6)
            self.assertEqual(list(Path(temporary).glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
