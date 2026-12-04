import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src import baseline, dataset, hidden_size_study as design, train
from src.compare_hidden_sizes import (
    analyze, collect_runs, load_capacity_cohort, pareto_frontier, plan_runs, verify_reused_runs,
)
from src.compare_seeds import CompletedRun, StudyData
from src.hidden_size_plots import make_figures
from src.training_artifacts import PHASE5_SETTINGS, STUDY_SEEDS, save_json


def sample_split(years):
    ids = pd.DataFrame({"Year": years, "EventName": ["A", "A", "A", "B"], "Driver": "VER", "LapNumber": [8, 9, 10, 8]})
    y = np.array([90., 91., 92., 93.])
    return dataset.SequenceSplit(np.zeros((4, 5, 2)), y, ids, np.tile(y[:, None] - 1, (1, 5)))


class HiddenSizeTests(unittest.TestCase):
    def setUp(self):
        self.validation = sample_split([2024] * 4)
        self.study = StudyData(self.validation.target_ids.assign(**{baseline.ACTUAL: self.validation.y}),
                               np.ones(4), {**PHASE5_SETTINGS, "epochs": 2, "patience": 1, "validation_samples": 4,
                                            "sequence_length": 5, "target_history_length": 5, "smoke": False}, {})
        self.counts = design.model_parameter_counts(67)

    def save_archive(self, root):
        for arch in design.BASE_RUNS:
            for seed in STUDY_SEEDS:
                name = design.reference_id(arch, seed)
                out = root / name
                out.mkdir()
                save_json(out / "config.json", {
                    **self.study.settings, "experiment_id": name, "architecture": arch, "prediction_mode": "residual",
                    "seed": seed, "parameter_count": self.counts[arch, 64], "device": "cuda:0", "hidden_size": 64,
                })
                predicted = self.validation.y + 0.5
                metrics = baseline.regression_metrics(self.validation.y, predicted)
                save_json(out / "metrics.json", {
                    **metrics, "experiment_id": name, "epochs_completed": 2, "best_epoch": 1, "stop_reason": "patience",
                    "training_time_seconds": 2.0,
                })
                pd.DataFrame({"epoch": [1, 2], "validation_mae_seconds": [0.5, 0.6],
                              "early_stopping_counter": [0, 1], "epoch_seconds": [1., 1.]
                              }).to_csv(out / "history.csv", index=False)
                self.study.reference.assign(**{baseline.PREDICTED: predicted}).iloc[::-1].to_csv(
                    out / "validation_predictions.csv", index=False,
                )

    def test_manifest_has_18_unique_ids_and_only_changes_width_and_seed_in_training_options(self):
        self.assertEqual(len({name.casefold() for name in design.CAPACITY_RUNS}), 18)
        self.assertEqual(set(design.CAPACITY_RUNS.values()), {
            (arch, width, seed) for arch in design.BASE_RUNS for width in (32, 128) for seed in STUDY_SEEDS
        })
        for name, (arch, width, seed) in design.CAPACITY_RUNS.items():
            config = train.TrainConfig(name, arch, "residual", hidden_size=width, seed=seed)
            self.assertEqual(config.validate(), (5, 5))
            for field in (PHASE5_SETTINGS.keys() & vars(config).keys()) - {"hidden_size"}:
                self.assertEqual(getattr(config, field), PHASE5_SETTINGS[field])
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            train.TrainConfig("CAP_GRU_H32_S42", "gru", "residual", hidden_size=64).validate()
        with self.assertRaisesRegex(ValueError, "target_history_length"):
            train.TrainConfig("CAP_GRU_H32_S42", "gru", "residual", target_history_length=10, hidden_size=32).validate()

    def test_live_parameter_counts_at_each_width(self):
        expected = {"rnn": (3265, 8577, 25345), "lstm": (12961, 34113, 100993), "gru": (9729, 25601, 75777)}
        for arch, counts in expected.items():
            self.assertEqual(tuple(self.counts[arch, width] for width in design.WIDTHS), counts)

    def test_reuses_exactly_the_nine_archived_residual_runs_and_verifies_parameter_count(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.save_archive(root)
            reused = verify_reused_runs(root, self.study, self.counts)
            self.assertEqual(set(reused), {design.reference_id(arch, seed)
                                         for arch in design.BASE_RUNS for seed in STUDY_SEEDS})
            with self.assertRaisesRegex(ValueError, "DL04 parameter count"):
                verify_reused_runs(root, self.study, {**self.counts, ("rnn", 64): 999})

    def test_archive_target_alignment_rejects_different_targets_and_actual_lap_times(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.save_archive(root)
            path = root / "DL04_s123" / "validation_predictions.csv"
            original = pd.read_csv(path)
            for rows, message in (
                (original.assign(Driver="NOR"), "identifiers differ"),
                (original.assign(**{baseline.ACTUAL: original[baseline.ACTUAL] + 0.1}), "Observed lap times differ"),
            ):
                rows.to_csv(path, index=False)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, f"DL04_s123: .*{message}"):
                    verify_reused_runs(root, self.study, self.counts)

    def test_plan_skips_verified_run_resumes_latest_and_refuses_incomplete_analysis(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            name = "CAP_RNN_H32_S42"
            complete, partial = root / name, root / "CAP_RNN_H32_S123"
            complete.mkdir()
            partial.mkdir()
            (complete / "metrics.json").touch()
            (partial / "latest.pt").touch()
            reused = {}
            for case, (architecture, _, seed) in design.CAPACITY_RUNS.items():
                archived = design.reference_id(architecture, seed)
                reused[archived] = CompletedRun({
                    **design.expected_run(case), **design.COUNTS, "experiment_id": archived,
                    "parameter_count": self.counts[architecture, 64], "hidden_size": 64, "device": "cuda:0",
                }, {}, np.array([]))
            candidate = {**reused["DL04"].config, "experiment_id": name, "hidden_size": 32, "parameter_count": 3265}
            with patch("src.compare_hidden_sizes.read_completed_run", return_value=CompletedRun(candidate, {}, np.array([]))):
                plan = {row["experiment_id"]: row["action"] for row in plan_runs(root, self.study, reused, self.counts)}
            self.assertEqual((plan[complete.name], plan[partial.name]), ("skip", "resume"))
            self.assertEqual(sum(value == "train" for value in plan.values()), 16)
            with self.assertRaisesRegex(ValueError, "Missing or unfinished: CAP_RNN_H32_S123"):
                collect_runs(root, self.study, reused, self.counts)
            broken = {**candidate, "parameter_count": 999}
            with patch("src.compare_hidden_sizes.read_completed_run", return_value=CompletedRun(broken, {}, np.array([]))):
                with self.assertRaisesRegex(ValueError, "parameter_count"):
                    plan_runs(root, self.study, reused, self.counts)

    def test_capacity_loader_opens_only_original_train_and_validation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            sequences = root / "sequences_5"
            sequences.mkdir()
            dataset.save_split(sequences / "train.npz", sample_split([2022, 2022, 2023, 2023]))
            dataset.save_split(sequences / "validation.npz", self.validation)
            (sequences / "test.npz").write_bytes(b"must stay unopened")
            save_json(sequences / "preprocessing.json", {
                "sequence_length": 5, "target_history_length": 5, "feature_names": ["x", "y"],
                "splits": {split: {"X_shape": [4, 5, 2]} for split in ("train", "validation")},
            })
            self.study.reference.assign(model="persistence", sequence_length=5, target_history_length=5,
                                        **{baseline.PREDICTED: self.validation.y - 1}).to_csv(
                root / "baseline_predictions_validation.csv", index=False,
            )
            with (patch("src.compare_hidden_sizes.COUNTS", {"train_samples": 4, "validation_samples": 4}),
                  patch.object(baseline, "load_sequence_split", wraps=dataset.load_sequence_split) as load):
                study = load_capacity_cohort(root, root)
            self.assertEqual([call.args[1] for call in load.call_args_list], ["train", "validation"])
            np.testing.assert_array_equal(study.persistence_errors, np.ones(4))
            with (patch.object(train, "PROCESSED_DIR", root),
                  patch.object(train, "run_experiment") as fit,
                  patch.object(baseline, "load_sequence_split", wraps=dataset.load_sequence_split) as load):
                train.main(["--experiment-id", "CAP_RNN_H32_S42", "--architecture", "rnn", "--prediction-mode",
                            "residual", "--hidden-size", "32", "--seed", "42", "--device", "cuda:0"])
            self.assertEqual([call.args[1] for call in load.call_args_list], ["train", "validation"])
            self.assertEqual(fit.call_args.args[4], design.RESULTS_DIR / "runs" / "CAP_RNN_H32_S42")

    def test_pareto_keeps_exact_ties_and_rejects_dominated_points(self):
        summary = pd.DataFrame({"parameter_count": [10, 20, 20, 20, 30, 40],
                                "mean_mae_seconds": [0.5, 0.4, 0.4, 0.6, 0.4, 0.3]})
        np.testing.assert_array_equal(pareto_frontier(summary), [True, True, True, False, False, True])

    def test_aggregates_metrics_bootstraps_against_matching_width64_and_renders_in_memory(self):
        runs = {}
        for architecture in design.BASE_RUNS:
            for width in design.WIDTHS:
                for seed in STUDY_SEEDS:
                    name = (design.reference_id(architecture, seed) if width == 64
                            else f"CAP_{architecture.upper()}_H{width}_S{seed}")
                    shift = {32: 0.6, 64: 0.8, 128: 1.0}[width] + STUDY_SEEDS.index(seed) / 10
                    predicted = self.validation.y + shift
                    runs[name] = CompletedRun({"parameter_count": self.counts[architecture, width], "device_name": "CPU"},
                                              {**baseline.regression_metrics(self.validation.y, predicted),
                                               "training_time_seconds": 8, "epochs_completed": 4, "best_epoch": 2},
                                              np.abs(predicted - self.validation.y))
        seeds, summary, bootstrap, frontier = analyze(runs, self.study)
        self.assertEqual((len(seeds), len(summary), len(bootstrap), len(frontier)), (27, 9, 6, 1))
        self.assertEqual(seeds["reused_phase_6a"].sum(), 9)
        row = summary.set_index("configuration").loc["CAP_RNN_H32"]
        for field, value in {"mean_mae_seconds": 0.7, "std_mae_seconds": 0.1, "min_mae_seconds": 0.6,
                             "max_mae_seconds": 0.8, "mean_rmse_seconds": 0.7, "mean_time_per_epoch_seconds": 2,
                             "seeds_beating_persistence": 3, "mae_improvement_vs_persistence_pct": 30}.items():
            self.assertAlmostEqual(row[field], value)
        pair = bootstrap.set_index("configuration").loc["CAP_LSTM_H32"]
        self.assertEqual(pair["reference_configuration"], "CAP_LSTM_H64")
        self.assertEqual(pair["bootstrap_replicates"], 10_000)
        np.testing.assert_allclose(pair[["mean_mae_difference_seconds", "ci95_lower_seconds", "ci95_upper_seconds"]]
                                   .to_numpy(dtype=float), -0.2)
        names = []

        def draw(figure, path, dpi):
            self.assertEqual(dpi, 300)
            figure.canvas.draw()
            names.append(path.name)

        with TemporaryDirectory() as temporary, patch.object(Figure, "savefig", autospec=True, side_effect=draw):
            make_figures(Path(temporary), seeds, summary, bootstrap)
            self.assertEqual(len(set(names)), 6)
            self.assertEqual(list(Path(temporary).glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
