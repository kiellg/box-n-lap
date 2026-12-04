import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.baseline import ACTUAL, PREDICTED, regression_metrics
from src.compare_seeds import (
    StudyData, analyze, collect_seed_runs, paired_race_bootstrap, plan_seed_runs, read_completed_run,
    summarize_seeds, verify_seed42,
)
from src.seed_plots import make_figures
from src.train import TrainConfig, start_or_resume
from src.training_artifacts import EXPERIMENTS, SEED_RUNS, STUDY_SEEDS, save_json


class SeedStudyTests(unittest.TestCase):
    def setUp(self):
        self.actual = np.array([90.0, 91.0, 100.0, 102.0])
        reference = pd.DataFrame({"Year": 2024, "EventName": ["Bahrain Grand Prix"] * 3 + ["British Grand Prix"],
                                  "Driver": "VER", "LapNumber": [10, 11, 12, 10], ACTUAL: self.actual})
        self.study = StudyData(reference, np.ones(4), {"smoke": False, "epochs": 2, "patience": 1,
                               "validation_samples": 4, "train_digest": "fixed", "huber_delta": 1.0}, {})

    def save_run(self, root, case, seed=42, **settings):
        experiment_id = case if seed == 42 else f"{case}_s{seed}"
        directory = root / experiment_id
        directory.mkdir()
        architecture, mode = EXPERIMENTS[case]
        config = {**self.study.settings, "experiment_id": experiment_id, "seed": seed, "architecture": architecture,
                  "prediction_mode": mode, "device": "cuda:0", "parameter_count": 10, **settings}
        # The seeds give forecasts on opposite sides of the outcome, with different absolute errors.
        shift = {42: 0.5, 123: -0.5, 2026: 1.0}[seed]
        predicted = self.actual + shift
        scores = regression_metrics(self.actual, predicted)
        save_json(directory / "config.json", config)
        save_json(directory / "metrics.json", {**scores, "experiment_id": experiment_id, "epochs_completed": 2,
                  "best_epoch": 1, "stop_reason": "patience", "training_time_seconds": 3.0})
        pd.DataFrame({"epoch": [1, 2], "validation_mae_seconds": [scores["mae_seconds"], scores["mae_seconds"] + 1],
                      "early_stopping_counter": [0, 1], "epoch_seconds": [1.0, 2.0]}
                     ).to_csv(directory / "history.csv", index=False)
        self.study.reference.assign(**{PREDICTED: predicted}).iloc[::-1].to_csv(
            directory / "validation_predictions.csv", index=False,
        )
        return directory

    def seed42(self, root):
        for case in EXPERIMENTS:
            self.save_run(root, case)
        return verify_seed42(root, self.study)

    def test_ids_are_unique_and_bound_to_their_seed_case(self):
        identifiers = [*EXPERIMENTS, *SEED_RUNS]
        self.assertEqual(len(set(name.casefold() for name in identifiers)), 18)
        self.assertEqual(set(SEED_RUNS.values()), {(case, seed) for case in EXPERIMENTS for seed in STUDY_SEEDS[1:]})
        self.assertEqual(TrainConfig("DL06_s2026", "gru", "residual", seed=2026).validate(), (5, 5))
        for case in (TrainConfig("dl06_s2026", "gru", "residual", seed=2026),
                     TrainConfig("DL06_s2026", "gru", "direct", seed=2026),
                     TrainConfig("DL06_s2026", "gru", "residual", seed=123)):
            with self.subTest(config=case), self.assertRaisesRegex(ValueError, "Use DL06_s2026"):
                case.validate()

    def test_configurations_must_match_their_seed42_settings(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            anchors = self.seed42(root)
            self.save_run(root, "DL01", 123, huber_delta=0.5, train_digest="changed")
            with self.assertRaisesRegex(ValueError, "DL01_s123.*huber_delta, train_digest"):
                plan_seed_runs(root, anchors, self.study)
            self.study.settings["train_digest"] = "different from all archived runs"
            with self.assertRaisesRegex(ValueError, "DL01 seed 42.*train_digest"):
                verify_seed42(root, self.study)

    def test_checks_the_target_keys_and_actual_values_after_alignment(self):
        with TemporaryDirectory() as temp:
            directory = self.save_run(Path(temp), "DL01")
            run = read_completed_run(directory, self.study)
            np.testing.assert_array_equal(run.absolute_errors, np.full(4, 0.5))
            path = directory / "validation_predictions.csv"
            predictions = pd.read_csv(path)
            for rows, message in (
                (predictions.assign(Driver="NOR"), "Validation target identifiers differ"),
                (predictions.assign(**{ACTUAL: predictions[ACTUAL] + 1}), "Observed lap times differ"),
                (predictions.assign(Year=2025), "validation requires only"),
            ):
                rows.to_csv(path, index=False)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    read_completed_run(directory, self.study)

    def test_summary_uses_sample_sd_and_means_of_per_seed_timings(self):
        metrics = pd.DataFrame({
            "configuration": "DL04", "architecture": "rnn", "prediction_mode": "residual", "parameter_count": 8,
            "seed": STUDY_SEEDS, "mae_seconds": [0.3, 0.4, 0.5], "rmse_seconds": [0.7, 0.8, 0.9],
            "r2": [0.9, 0.8, 0.7], "training_time_seconds": [10, 12, 24], "epochs_completed": [10, 4, 6],
        })
        row = summarize_seeds(metrics, 0.5).iloc[0]
        for key, expected in {
            "mean_mae_seconds": 0.4, "std_mae_seconds": 0.1, "min_mae_seconds": 0.3, "max_mae_seconds": 0.5,
            "mean_rmse_seconds": 0.8, "std_rmse_seconds": 0.1, "mean_r2": 0.8, "seed_count": 3,
            "mae_improvement_vs_persistence_pct": 20, "seeds_beating_persistence": 2,
            "mean_training_time_seconds": 46 / 3, "mean_time_per_epoch_seconds": 8 / 3,
        }.items():
            with self.subTest(statistic=key):
                self.assertAlmostEqual(row[key], expected)

    def test_bootstrap_resamples_whole_races_with_pooled_lap_weighting(self):
        races = pd.DataFrame({"n_samples": [1, 3], "persistence": [1.0, 1.0],
                              "DL04": [2.0, 0.0], "DL05": [0.75, 0.75], "DL06": [0.0, 2.0]})
        result = paired_race_bootstrap(races).set_index("configuration")
        pd.testing.assert_frame_equal(result, paired_race_bootstrap(races).set_index("configuration"))
        self.assertEqual(result.loc["DL04", "mean_mae_difference_seconds"], -0.5)
        self.assertEqual(result.loc["DL06", "mean_mae_difference_seconds"], 0.5)
        self.assertEqual(result.loc["DL04", ["ci95_lower_seconds", "ci95_upper_seconds"]].tolist(), [-1.0, 1.0])
        self.assertEqual(result.loc["DL05", ["ci95_lower_seconds", "ci95_upper_seconds"]].tolist(), [-0.25, -0.25])
        self.assertEqual(result.loc["DL04", "bootstrap_replicates"], 10_000)
        with self.assertRaisesRegex(ValueError, "at least two races"):
            paired_race_bootstrap(races.iloc[:1])

    def test_runner_plan_distinguishes_verified_complete_resume_and_absent(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            anchors = self.seed42(root)
            complete = self.save_run(root, "DL01", 123)
            partial = root / "DL02_s123"
            partial.mkdir()
            (partial / "latest.pt").touch()
            statuses = {row["experiment_id"]: row["action"] for row in plan_seed_runs(root, anchors, self.study)}
            self.assertEqual((statuses["DL01_s123"], statuses["DL02_s123"], statuses["DL03_s123"]),
                             ("skip", "resume", "train"))
            self.assertEqual(sum(action == "train" for action in statuses.values()), 10)
            with self.assertRaisesRegex(ValueError, "Missing or unfinished: DL02_s123"):
                collect_seed_runs(root, anchors, self.study)
            (complete / "history.csv").unlink()
            with self.assertRaisesRegex(ValueError, "DL01_s123 is incomplete.*history.csv"):
                plan_seed_runs(root, anchors, self.study)
            config = {"experiment_id": "DL01_s123", "smoke": False}
            with self.assertRaisesRegex(ValueError, "Experiment already completed"):
                start_or_resume(complete, config, None, None, None, None, resume=True)

    def test_rejects_a_run_that_claims_completion_before_early_stopping_or_budget(self):
        with TemporaryDirectory() as temp:
            directory = self.save_run(Path(temp), "DL01", 123, epochs=4, patience=3)
            with self.assertRaisesRegex(ValueError, "inconsistent or incomplete training history"):
                read_completed_run(directory, self.study)

    def test_analysis_averages_seed_errors_and_renders_six_figures_in_memory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            anchors = self.seed42(root)
            for case, seed in SEED_RUNS.values():
                self.save_run(root, case, seed)
            metrics, summary, bootstrap, races = analyze(collect_seed_runs(root, anchors, self.study), self.study)
            self.assertEqual((len(metrics), len(summary), len(bootstrap), len(races)), (18, 6, 3, 14))
            np.testing.assert_allclose(summary["mean_mae_seconds"], 2 / 3)
            np.testing.assert_allclose(bootstrap["mean_mae_difference_seconds"], -1 / 3)
            checked = []

            def draw(figure, path, dpi):
                self.assertEqual(dpi, 300)
                self.assertTrue(figure.axes)
                figure.canvas.draw()
                checked.append(path.name)

            with patch.object(Figure, "savefig", autospec=True, side_effect=draw):
                make_figures(root, metrics, summary, bootstrap, races)
            self.assertEqual(len(set(checked)), 6)
            self.assertEqual(list(root.glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
