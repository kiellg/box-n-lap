import csv
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from src import baseline, dataset, train
from src.compare_recurrent import collect_comparison
from src.recurrent_evaluation import TargetTransform, Validation, align_validation, validation_rows
from src.recurrent_plots import make_figures
from src.training_artifacts import EXPERIMENTS, load_checkpoint, save_json


def example_split(years):
    ids = pd.DataFrame({"Year": years, "EventName": "Bahrain Grand Prix", "Driver": "VER",
                        "LapNumber": np.arange(6, 6 + len(years))})
    X = np.random.default_rng(8).normal(size=(len(years), 5, 2))
    seconds = np.arange(90, 90 + len(years), dtype=float)
    history = seconds[:, None] + np.arange(-4, 1)
    return dataset.SequenceSplit(X, seconds + np.linspace(-0.25, 0.25, len(years)), ids, history)


class RecurrentTests(unittest.TestCase):
    def setUp(self):
        self.training = example_split([2022, 2022, 2023, 2023])
        self.validation = example_split([2024] * 4)

    def test_model_shapes_default_parameter_counts_and_configurable_dimensions(self):
        for name, cls in train.ARCHITECTURES.items():
            with self.subTest(architecture=name):
                model = cls(67)
                self.assertEqual(model(torch.zeros(3, 5, 67)).shape, (3,))
                expected = {"rnn": 8577, "lstm": 34113, "gru": 25601}
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), expected[name])
                model = cls(3, hidden_size=7, num_layers=2, dropout=0.2).eval()
                self.assertEqual(model(torch.zeros(1, 10, 3)).shape, (1,))
                self.assertEqual(model.recurrent.num_layers, 2)
                self.assertEqual(model.head.in_features, 7)
                self.assertEqual(model.recurrent.dropout, 0.2)
                self.assertEqual(model.dropout.p, 0.2)

    def test_norm_fits_training_only_and_round_trips_both_modes(self):
        validation = replace(self.validation, y=self.validation.y + 400)
        for mode in ("direct", "residual"):
            with self.subTest(mode=mode):
                transform = TargetTransform.fit(mode, self.training)
                self.assertAlmostEqual(transform.encode(self.training).mean(), 0)
                self.assertAlmostEqual(transform.encode(self.training).std(), 1)
                np.testing.assert_allclose(transform.decode(transform.encode(validation), validation.lap_time_history),
                                           validation.y)
                with self.assertRaisesRegex(ValueError, "train requires only"):
                    TargetTransform.fit(mode, validation)

    def test_residual_decodes_using_raw_seconds_and_metrics_use_seconds(self):
        transform = TargetTransform("residual", 0.5, 2.0)
        history = np.array([[85, 90], [90, 100]])
        predicted = transform.decode(np.array([0.75, -1.25]), history)
        np.testing.assert_array_equal(predicted, [92, 98])
        metrics = baseline.regression_metrics([90, 100], predicted)
        self.assertEqual(metrics, {"mae_seconds": 2.0, "rmse_seconds": 2.0, "r2": 0.84, "n_samples": 2})

    def test_alignment_reorders_and_rejects_wrong_or_duplicate_keys_and_values(self):
        data = self.validation
        reference = data.target_ids.assign(**{baseline.ACTUAL: data.y})
        predictions = validation_rows(data.target_ids, data.y, data.y - 1)
        pd.testing.assert_frame_equal(align_validation(reference, predictions.iloc[::-1]), predictions)
        for invalid, message in (
            (predictions.iloc[:-1], "identifiers differ"),
            (predictions.iloc[[0, 0, 2, 3]], "complete and unique"),
            (predictions.assign(Driver="HAM"), "identifiers differ"),
            (predictions.assign(**{baseline.ACTUAL: data.y + 1}), "Observed lap times differ"),
            (predictions.assign(Year=2025), "validation requires only"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                align_validation(reference, invalid)

    def test_validation_rejects_test_season_before_inference(self):
        reserved = example_split([2025] * 4)
        transform = TargetTransform.fit("direct", self.training)
        with self.assertRaisesRegex(ValueError, "validation requires only"):
            Validation(reserved, transform, torch.device("cpu"), 2)

    def test_validation_cli_loads_train_and_validation_only_and_keeps_smoke_isolated(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            sequences = root / "sequences_5"
            sequences.mkdir()
            dataset.save_split(sequences / "train.npz", self.training)
            dataset.save_split(sequences / "validation.npz", self.validation)
            save_json(sequences / "preprocessing.json", {
                "sequence_length": 5, "target_history_length": 5, "feature_names": ["LapTime", "TyreLife"],
                "splits": {"train": {"X_shape": [4, 5, 2]}, "validation": {"X_shape": [4, 5, 2]}},
            })
            with (patch.object(train, "PROCESSED_DIR", root), patch.object(train, "SMOKE_DIR", root / "smoke"),
                  patch.object(train, "record_experiment") as log,
                  patch.object(baseline, "load_sequence_split", wraps=dataset.load_sequence_split) as loader):
                train.main(["--experiment-id", "check", "--architecture", "gru", "--prediction-mode", "residual",
                            "--device", "cpu", "--epochs", "1", "--hidden-size", "4", "--smoke"])
            self.assertEqual([call.args[1] for call in loader.call_args_list], ["train", "validation"])
            log.assert_not_called()
            predictions = pd.read_csv(root / "smoke" / "check" / "validation_predictions.csv")
            pd.testing.assert_frame_equal(predictions[dataset.LAP_KEY], self.validation.target_ids)

    def test_interruption_and_resume_match_uninterrupted_state(self):
        options = train.TrainConfig("resume_check", "rnn", "residual", hidden_size=4, num_layers=2, dropout=0.2,
                                    batch_size=2, epochs=2, device="cpu", smoke=True)
        original = train.train_epoch

        def interrupt_second_epoch(*args, **kwargs):
            if args[-1].endswith("2/2"):
                raise KeyboardInterrupt
            return original(*args, **kwargs)

        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            resumed, continuous = Path(temp) / "resumed", Path(temp) / "continuous"
            common = (self.training, self.validation, ["LapTime", "TyreLife"])
            with patch.object(train, "train_epoch", side_effect=interrupt_second_epoch):
                with self.assertRaises(KeyboardInterrupt):
                    train.run_experiment(options, *common, resumed)
            first = load_checkpoint(resumed / "latest.pt")
            self.assertEqual(first["epoch"], 1)
            self.assertTrue(first["optimizer_state"]["state"])
            self.assertEqual(pd.read_csv(resumed / "history.csv")["epoch"].tolist(), [1])
            self.assertEqual(load_checkpoint(resumed / "best.pt")["epoch"], 1)
            with self.assertRaisesRegex(ValueError, "Resume requires the same"):
                train.run_experiment(replace(options, seed=12), *common, resumed, resume=True)
            train.run_experiment(options, *common, resumed, resume=True)
            train.run_experiment(options, *common, continuous)
            restarted = load_checkpoint(resumed / "latest.pt")
            expected = load_checkpoint(continuous / "latest.pt")
            self.assertEqual(restarted["epoch"], 2)
            self.assertEqual(restarted["early_stopping_counter"], expected["early_stopping_counter"])
            self.assertTrue(torch.equal(restarted["rng"]["torch"], expected["rng"]["torch"]))
            for key, tensor in expected["model_state"].items():
                torch.testing.assert_close(restarted["model_state"][key], tensor, rtol=0, atol=0)
            pd.testing.assert_frame_equal(pd.read_csv(resumed / "validation_predictions.csv"),
                                          pd.read_csv(continuous / "validation_predictions.csv"))

    def test_patience_restores_the_best_epoch_instead_of_the_latest(self):
        options = train.TrainConfig("early_stop", "rnn", "direct", hidden_size=3, epochs=2,
                                    patience=1, device="cpu", smoke=True)
        actual = self.validation.y
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            output = Path(temp)
            with patch.object(Validation, "predict", side_effect=[(actual + 1, 1), (actual + 2, 2), (actual + 1, 0.1)]):
                result = train.run_experiment(options, self.training, self.validation, ["LapTime", "TyreLife"], output)
            self.assertEqual(result["stop_reason"], "patience")
            self.assertEqual(result["epochs_completed"], 2)
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["mae_seconds"], 1)
            self.assertEqual(load_checkpoint(output / "latest.pt")["early_stopping_counter"], 1)

    def test_experiment_log_preserves_neural_fields_when_baselines_rerun(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "log.csv"
            log.write_text("experiment_id,model,validation_mae\nbaseline_persistence_5_targets_5,persistence,0.5\n",
                           encoding="utf-8")
            baseline.write_experiment_rows(log, {"DL03": {"experiment_id": "DL03", "model": "gru",
                                                           "prediction_mode": "direct", "parameter_count": 25601}})
            frame = pd.DataFrame([{"model": "persistence", "sequence_length": 5, "target_history_length": 5,
                                   "mae_seconds": 0.5, "rmse_seconds": 0.6, "r2": 0.9, "n_samples": 10,
                                   "training_time_seconds": None, "inference_time_seconds": 0.1}])
            baseline.update_experiment_log(log, frame)
            with log.open(newline="", encoding="utf-8") as stream:
                rows = {row["experiment_id"]: row for row in csv.DictReader(stream)}
            self.assertEqual(rows["DL03"]["prediction_mode"], "direct")
            self.assertEqual(rows["DL03"]["parameter_count"], "25601")
            self.assertEqual(rows["baseline_persistence_5_targets_5"]["validation_mae"], "0.5")

    def test_comparison_requires_full_runs_and_reports_common_cohort_improvement(self):
        reference = self.validation.target_ids.assign(**{baseline.ACTUAL: self.validation.y})
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(ValueError, "Complete all six"):
                collect_comparison(directory, directory, reference)
            for case, (architecture, mode) in EXPERIMENTS.items():
                output = directory / case
                output.mkdir()
                settings = {"smoke": False, "experiment_id": case, "architecture": architecture,
                            "prediction_mode": mode, "sequence_length": 5, "target_history_length": 5,
                            "epochs": 1, "patience": 10, "validation_samples": len(reference),
                            "parameter_count": 100, "input_size": 2, "device_name": "CPU"}
                save_json(output / "config.json", settings)
                predicted = self.validation.y + 1
                save_json(output / "metrics.json", {
                    "experiment_id": case, "epochs_completed": 1, "best_epoch": 1,
                    "training_time_seconds": 0.3, "inference_time_seconds": 0.01,
                    **baseline.regression_metrics(self.validation.y, predicted),
                })
                pd.DataFrame({"epoch": [1], "training_loss": [0.4], "validation_loss": [0.5],
                              "validation_mae_seconds": [1.0], "early_stopping_counter": [0]}
                             ).to_csv(output / "history.csv", index=False)
                reference.assign(**{baseline.PREDICTED: predicted}).iloc[::-1].to_csv(
                    output / "validation_predictions.csv", index=False,
                )

            cases = [{"model": name, "sequence_length": 5, "target_history_length": 5}
                     for name in baseline.MODELS]
            pd.concat([reference.assign(**case, **{baseline.PREDICTED: self.validation.y + 2}) for case in cases]
                      ).to_csv(directory / "baseline_predictions_validation.csv", index=False)
            pd.DataFrame(cases).assign(training_time_seconds=0.1, inference_time_seconds=0.01).to_csv(
                directory / "baseline_metrics.csv", index=False,
            )
            summary, predictions, races, histories = collect_comparison(directory, directory, reference)
            self.assertEqual(len(summary), 9)
            self.assertEqual(len(predictions), 36)
            self.assertEqual(len(races), 9)
            self.assertEqual(summary.loc[summary["model"].eq("DL01"), "mae_improvement_vs_persistence_pct"].item(), 50)
            rendered = []

            def draw(figure, path, dpi):
                self.assertEqual(dpi, 300)
                self.assertTrue(figure.axes)
                figure.canvas.draw()
                rendered.append(path.name)

            with patch.object(Figure, "savefig", autospec=True, side_effect=draw):
                make_figures(directory, summary, predictions, races, histories)
            self.assertEqual(len(set(rendered)), 9)
            self.assertEqual(list(directory.glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
