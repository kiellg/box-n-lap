import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from models import ARCHITECTURES
from src import baseline, dataset, feature_ablation as design, train
from src.compare_feature_ablation import (
    analyze, collect_runs, diagnose, plan_runs, prepare_study, residual_diagnostics, verify_new_run,
)
from src.compare_hidden_sizes import verify_reused_runs
from src.compare_seeds import CompletedRun, StudyData
from src.feature_ablation_plots import make_figures
from src.hidden_size_study import model_parameter_counts, reference_id
from src.recurrent_evaluation import TargetTransform
from src.training_artifacts import PHASE5_SETTINGS, STUDY_SEEDS, save_json


def feature_names():
    columns = ["Position", "Stint", "LapTime", "LapNumber", "TyreLife"]
    columns.extend(f"{name}_{i}" for name, count in (("Driver", 25), ("Team", 10), ("EventName", 24))
                   for i in range(count))
    columns.extend(["Compound_HARD", "Compound_MEDIUM", "Compound_SOFT"])
    return columns[::-1]


def sample_split(years):
    ids = pd.DataFrame({"Year": years, "EventName": ["A", "A", "A", "B"], "Driver": "VER", "LapNumber": [8, 9, 10, 8]})
    y = np.array([90., 91., 92., 93.])
    history = np.tile((y - [1., -0.2, 0.1, 2.])[:, None], (1, 5))
    X = np.arange(4 * 5 * 67, dtype=float).reshape(4, 5, 67)
    return dataset.SequenceSplit(X, y, ids, history)


class FeatureAblationTests(unittest.TestCase):
    def setUp(self):
        self.names = feature_names()
        self.training = sample_split([2022, 2022, 2023, 2023])
        self.validation = sample_split([2024] * 4)
        self.actual = self.validation.y
        self.last = self.validation.lap_time_history[:, -1]
        self.study = StudyData(self.validation.target_ids.assign(**{baseline.ACTUAL: self.actual}),
                               np.abs(self.actual - self.last), {}, {}, self.last)

    def test_groups_follow_encoded_feature_names_and_verify_actual_dimensions(self):
        tyre = design.feature_selection(self.names, "NOTYRE")
        self.assertEqual(set(tyre["removed_features"]), {"TyreLife", "Compound_HARD", "Compound_MEDIUM", "Compound_SOFT"})
        self.assertIn("Stint", tyre["selected_features"])
        self.assertIn("LapNumber", tyre["selected_features"])
        identity = design.feature_selection(self.names, "NOIDENTITY")
        self.assertEqual(len(identity["removed_features"]), 59)
        self.assertEqual(identity["selected_features"], [name for name in self.names if not name.startswith(
            ("Driver_", "Team_", "EventName_"))])
        self.assertEqual(design.feature_selection(self.names, "LAPONLY")["selected_features"], ["LapTime"])
        invalid = [name if name != "Compound_HARD" else "other" for name in self.names]
        with self.assertRaisesRegex(ValueError, "NOTYRE selected 64 inputs, expected 63"):
            design.feature_selection(invalid, "NOTYRE")

    def test_slices_the_encoded_columns_and_preserves_cohort_and_residual_scale(self):
        for name, width in design.FEATURE_COUNTS.items():
            with self.subTest(feature_set=name):
                selection = design.feature_selection(self.names, name)
                selected = design.select_features(self.training, self.names, selection)
                self.assertEqual(selected.X.shape, (4, 5, width))
                for index, feature in enumerate(selection["selected_features"]):
                    np.testing.assert_array_equal(selected.X[..., index], self.training.X[..., self.names.index(feature)])
                np.testing.assert_array_equal(selected.y, self.training.y)
                np.testing.assert_array_equal(selected.lap_time_history, self.training.lap_time_history)
                pd.testing.assert_frame_equal(selected.target_ids, self.training.target_ids)
                self.assertEqual(TargetTransform.fit("residual", selected), TargetTransform.fit("residual", self.training))
        self.assertEqual(self.training.X.shape[-1], 67)

    def test_manifest_and_instantiated_model_inputs_and_parameters(self):
        self.assertEqual(len(design.ABLATION_RUNS), 27)
        self.assertEqual(set(design.ABLATION_RUNS.values()), {(arch, features, seed) for arch in ARCHITECTURES
                         for features in ("NOTYRE", "NOIDENTITY", "LAPONLY") for seed in STUDY_SEEDS})
        for name, (arch, _, seed) in design.ABLATION_RUNS.items():
            config = train.TrainConfig(name, arch, "residual", seed=seed)
            self.assertEqual(config.validate(), (5, 5))
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            train.TrainConfig("ABL_RNN_LAPONLY_S42", "rnn", "residual", hidden_size=128).validate()
        for arch, cls in ARCHITECTURES.items():
            for feature_set in design.FEATURE_COUNTS:
                width = design.feature_selection(self.names, feature_set)["input_size"]
                model = cls(width)
                gates = {"rnn": 1, "gru": 3, "lstm": 4}[arch]
                self.assertEqual(sum(p.numel() for p in model.parameters()), gates * (64 * (width + 64) + 128) + 65)
                self.assertEqual(tuple(model(torch.zeros(2, 5, width)).shape), (2,))

    def test_original_cohort_loader_and_train_entry_point_exclude_test_set(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "sequences_5"
            folder.mkdir()
            dataset.save_split(folder / "train.npz", self.training)
            dataset.save_split(folder / "validation.npz", self.validation)
            (folder / "test.npz").write_bytes(b"must stay unopened")
            save_json(folder / "preprocessing.json", {"sequence_length": 5, "target_history_length": 5,
                      "feature_names": self.names, "splits": {split: {"X_shape": [4, 5, 67]}
                                                             for split in ("train", "validation")}})
            self.study.reference.assign(model="persistence", sequence_length=5, target_history_length=5,
                                        **{baseline.PREDICTED: self.last}).to_csv(
                root / "baseline_predictions_validation.csv", index=False)
            with (patch("src.compare_feature_ablation.COUNTS", {"train_samples": 4, "validation_samples": 4}),
                  patch.object(baseline, "load_sequence_split", wraps=dataset.load_sequence_split) as load):
                _, subsets = prepare_study(root, root)
            self.assertEqual([call.args[1] for call in load.call_args_list], ["train", "validation"])
            self.assertEqual(subsets["LAPONLY"][0]["input_size"], 1)
            with (patch.object(train, "PROCESSED_DIR", root), patch.object(train, "run_experiment") as fit,
                  patch.object(baseline, "load_sequence_split", wraps=dataset.load_sequence_split) as load):
                train.main(["--experiment-id", "ABL_RNN_LAPONLY_S42", "--architecture", "rnn",
                            "--prediction-mode", "residual", "--device", "cuda:0"])
            self.assertEqual([call.args[1] for call in load.call_args_list], ["train", "validation"])
            self.assertEqual(fit.call_args.args[4], design.RESULTS_DIR / "runs" / "ABL_RNN_LAPONLY_S42")

    def test_reuse_and_plan_protect_full_feature_archives_and_validate_subsets(self):
        archives = {}
        for arch in ARCHITECTURES:
            for seed in STUDY_SEEDS:
                name = reference_id(arch, seed)
                archives[name] = CompletedRun({**PHASE5_SETTINGS, **design.COUNTS, "experiment_id": name,
                    "architecture": arch, "seed": seed, "input_size": 67, "sequence_length": 5, "target_history_length": 5,
                    "device": "cuda:0", "prediction_mode": "residual", "smoke": False, "feature_names": self.names,
                    "train_digest": "train", "validation_digest": "validation",
                    "parameter_count": model_parameter_counts(67)[arch, 64]}, {}, np.array([]))
        anchors = {reference_id(arch, 42): archives[reference_id(arch, 42)] for arch in ARCHITECTURES}
        with (patch("src.compare_hidden_sizes.verify_seed42", return_value=anchors),
              patch("src.compare_hidden_sizes.read_completed_run", side_effect=lambda path, _: archives[path.name])):
            reused = verify_reused_runs(Path("unused"), self.study, model_parameter_counts(67))
        self.assertEqual(set(reused), set(archives))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            partial = root / "ABL_RNN_LAPONLY_S42"
            partial.mkdir()
            (partial / "latest.pt").touch()
            plan = {item["experiment_id"]: item["action"] for item in plan_runs(root, self.study, reused, {})}
            self.assertEqual(plan[partial.name], "resume")
            self.assertEqual(len(plan), 27)
            self.assertTrue(set(plan).isdisjoint(reused))
            with self.assertRaisesRegex(ValueError, "Complete all 27 new runs"):
                collect_runs(root, self.study, reused, {})
        selected = design.feature_selection(self.names, "LAPONLY")
        fingerprints = {"train_digest": "short_train", "validation_digest": "short_validation"}
        config = {**reused["DL04"].config, "experiment_id": "ABL_RNN_LAPONLY_S42", "input_size": 1,
                  "feature_names": ["LapTime"], "feature_selection": selected, "parameter_count": 4353,
                  "source_feature_names": self.names, "source_train_digest": "train",
                  "source_validation_digest": "validation", **fingerprints}
        subsets = {"LAPONLY": (selected, fingerprints, {"rnn": 4353})}
        verify_new_run(config["experiment_id"], config, reused, subsets)
        with self.assertRaisesRegex(ValueError, "source_train_digest"):
            verify_new_run(config["experiment_id"], {**config, "source_train_digest": "wrong"}, reused, subsets)

    def test_training_uses_one_input_and_preserves_the_residual_transform(self):
        config = train.TrainConfig("ABL_RNN_LAPONLY_S42", "rnn", "residual", epochs=1, device="cpu", smoke=True)
        with TemporaryDirectory() as temp:
            output = Path(temp)
            train.run_experiment(config, self.training, self.validation, self.names, output)
            saved = train.read_json(output / "config.json")
            self.assertEqual((saved["feature_names"], saved["input_size"], saved["parameter_count"]), (["LapTime"], 1, 4353))
            self.assertEqual(saved["source_feature_names"], self.names)
            best = train.load_checkpoint(output / "best.pt")
            self.assertEqual(best["target_transform"], vars(TargetTransform.fit("residual", self.training)))

    def test_residual_diagnostics_and_aggregation_with_synthetic_runs(self):
        histories = pd.DataFrame({"epoch": [1, 2], "training_loss": [0.3, 0.2], "validation_mae_seconds": [0.5, 0.6]})
        actual_change = self.actual - self.last
        stats = residual_diagnostics(actual_change / 2, actual_change, histories,
                                     {"best_epoch": 1, "epochs_completed": 2, "stop_reason": "epoch_budget"})
        self.assertAlmostEqual(stats["correlation_with_actual_change"], 1)
        self.assertAlmostEqual(stats["mean_absolute_correction_seconds"], np.abs(actual_change / 2).mean())
        self.assertAlmostEqual(stats["std_correction_seconds"], (actual_change / 2).std(ddof=1))
        small = residual_diagnostics(np.array([-0.009, 0.0, 0.01, 0.02]), actual_change, histories,
                                     {"best_epoch": 1, "epochs_completed": 2, "stop_reason": "epoch_budget"})
        self.assertEqual(small["fraction_below_0_01_seconds"], 0.5)
        runs = {}
        for feature_set, width in design.FEATURE_COUNTS.items():
            for arch, cls in ARCHITECTURES.items():
                for seed in STUDY_SEEDS:
                    name = reference_id(arch, seed) if feature_set == "FULL" else f"ABL_{arch.upper()}_{feature_set}_S{seed}"
                    error = (0.5 if feature_set == "FULL" else 0.7) + STUDY_SEEDS.index(seed) / 10
                    predicted = self.actual + error
                    config = {"input_size": width, "parameter_count": sum(p.numel() for p in cls(width).parameters()),
                              "device_name": "Fixture"}
                    metrics = {**baseline.regression_metrics(self.actual, predicted), "training_time_seconds": 8,
                               "epochs_completed": 2, "best_epoch": 1, "stop_reason": "epoch_budget"}
                    runs[name] = CompletedRun(config, metrics, np.abs(predicted - self.actual), predicted, histories)
        seeds, summary, pairs = analyze(runs, self.study)
        diagnostics, diagnostic_summary, curves, actual_summary, actual, corrections = diagnose(
            runs, self.study, design.FEATURE_COUNTS)
        self.assertEqual((len(seeds), len(summary), len(pairs), len(diagnostics), len(curves)), (36, 12, 21, 36, 72))
        self.assertAlmostEqual(actual_summary["mean_seconds"].item(), actual_change.mean())
        row = summary.set_index("configuration").loc["ABL_RNN_LAPONLY"]
        self.assertAlmostEqual(row["mean_mae_seconds"], 0.8)
        self.assertAlmostEqual(row["std_mae_seconds"], 0.1)
        self.assertAlmostEqual(row["mae_difference_vs_full_seconds"], 0.2)
        pair = pairs.loc[pairs["configuration"].eq("ABL_RNN_LAPONLY")
                         & pairs["reference_configuration"].eq("ABL_RNN_FULL")].iloc[0]
        self.assertAlmostEqual(pair["mean_mae_difference_seconds"], 0.2)
        self.assertEqual(pair["bootstrap_replicates"], 10_000)
        rendered = []

        def draw(figure, path, dpi):
            self.assertEqual(dpi, 300)
            figure.canvas.draw()
            rendered.append(path.name)

        with TemporaryDirectory() as temp, patch.object(Figure, "savefig", autospec=True, side_effect=draw):
            make_figures(Path(temp), seeds, summary, pairs, diagnostic_summary, actual, corrections)
            self.assertEqual(len(set(rendered)), 7)
            self.assertEqual(list(Path(temp).glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
