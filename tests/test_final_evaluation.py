import copy
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from torch import nn

from models import ARCHITECTURES
from src import evaluate_final as evaluator
from src.baseline import ACTUAL, MODELS, PREDICTED
from src.dataset import SequenceSplit
from src.feature_ablation import feature_selection
from src.final_manifest import (
    COHORT, METADATA_PATH, PRIMARY, configuration_name, restore_checkpoint, selection_plan, sha256, verify_manifest,
)
from src.final_test_plots import make_figures
from src.preprocess import ROOT
from src.recurrent_evaluation import TargetTransform, align_predictions
from src.training_artifacts import STUDY_SEEDS


def features():
    names = ["Position", "Stint", "TyreLife", "LapNumber", "LapTime"]
    names.extend(f"{group}_{i}" for group, count in (("Driver", 25), ("Team", 10), ("EventName", 24))
                 for i in range(count))
    return names + ["Compound_HARD", "Compound_MEDIUM", "Compound_SOFT"]


def sample(years):
    keys = pd.DataFrame({"Year": years, "EventName": ["A", "A", "A", "B"], "Driver": ["VER", "VER", "NOR", "VER"],
                         "LapNumber": [9, 10, 9, 9]})
    y = np.array([90., 91., 92., 93.])
    X = np.ones((4, 5, 67))
    X[:, :, features().index("LapTime")] = 2.0
    history = np.tile(y[:, None] - 1, (1, 5))
    return SequenceSplit(X, y, keys, history)


class FirstFeature(nn.Module):
    def forward(self, X):
        return X[:, -1, 0]


def fixture(root):
    metadata = {"sequence_length": 5, "target_history_length": 5, "target_unit": "seconds", "feature_names": features(),
                "splits": {split: {"X_shape": [COHORT[f"{split}_targets"], 5, 67], "y_shape": [COHORT[f"{split}_targets"]]}
                           for split in ("train", "validation", "test")}}
    path = root / METADATA_PATH
    path.parent.mkdir(parents=True)
    blob = json.dumps(metadata).encode()
    path.write_bytes(blob)
    manifest = {
        "schema_version": 1, "completed_validation_runs": 90, "cohort": copy.deepcopy(COHORT),
        "seeds": list(STUDY_SEEDS), "primary_comparison": {"configuration": PRIMARY, "reference": "persistence"},
        "preprocessing": {"path": METADATA_PATH, "sha256": sha256(blob), "ordered_feature_names": features()},
        "train_digest": "a" * 64, "bootstrap": {"replicates": 10_000, "seed": 401, "unit": "Grand Prix"},
        "baselines": [{"configuration": name, "validation_mae_seconds": 1.2} for name in MODELS], "models": [],
    }
    for name, (arch, mode, width, group, seed, directory) in selection_plan().items():
        selection = feature_selection(features(), group)
        n = selection["input_size"]
        model = ARCHITECTURES[arch](n, width)
        transform = {"mode": mode, "mean": 90. if mode == "direct" else 0., "scale": 0.25}
        manifest["models"].append({
            "experiment_id": name, "configuration": configuration_name(arch, mode, width, group),
            "architecture": arch, "prediction_mode": mode, "hidden_size": width, "seed": seed, "feature_set": group,
            "ordered_feature_names": selection["selected_features"], "sequence_length": 5, "target_history_length": 5,
            "input_size": n, "num_layers": 1, "dropout": 0., "batch_size": 128,
            "checkpoint_path": (directory / "best.pt").relative_to(ROOT).as_posix(),
            "checkpoint_sha256": "b" * 64, "preprocessing_sha256": sha256(blob),
            "validation_mae_seconds": 0.5, "best_epoch": 1, "target_transform": transform,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        })
    return manifest, metadata


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest, self.metadata = fixture(self.root)
        self.train = sample([2022, 2022, 2023, 2023])
        self.test = sample([2025] * 4)

    def test_exact_frozen_design_rejects_missing_duplicate_or_wrong_cohort_runs(self):
        self.assertEqual(verify_manifest(self.manifest, self.root), self.metadata)
        self.assertEqual(len(self.manifest["models"]), 30)
        self.assertEqual(len({row["configuration"] for row in self.manifest["models"]}), 10)
        bad = copy.deepcopy(self.manifest)
        bad["models"][0] = bad["models"][1]
        with self.assertRaisesRegex(ValueError, "30 distinct"):
            verify_manifest(bad, self.root)
        self.manifest["models"][0]["target_history_length"] = 10
        with self.assertRaisesRegex(ValueError, "differs from the frozen selection"):
            verify_manifest(self.manifest, self.root)

    def test_manifest_rejects_changed_metadata_and_wrong_feature_order(self):
        path = self.root / METADATA_PATH
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            verify_manifest(self.manifest, self.root)
        changed = {**self.metadata, "feature_names": features()[::-1]}
        path.write_text(json.dumps(changed))
        self.manifest["preprocessing"]["sha256"] = sha256(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "frozen feature order"):
            verify_manifest(self.manifest, self.root)

    def test_checkpoint_hash_configuration_and_exact_model_restoration(self):
        row = next(row for row in self.manifest["models"] if row["configuration"] == PRIMARY)
        model = ARCHITECTURES["lstm"](1, 64)
        config = {**row, "feature_names": ["LapTime"], "source_feature_names": features(), "smoke": False,
                  "source_train_digest": self.manifest["train_digest"], "train_samples": COHORT["train_targets"],
                  "validation_samples": COHORT["validation_targets"]}
        saved = {"config": config, "model_state": model.state_dict(), "epoch": 1, "target_transform": row["target_transform"]}
        path = self.root / row["checkpoint_path"]
        path.parent.mkdir(parents=True)
        torch.save(saved, path)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            restore_checkpoint(self.root, row, self.manifest)
        row["checkpoint_sha256"] = sha256(path.read_bytes())
        restored, transform = restore_checkpoint(self.root, row, self.manifest)
        self.assertEqual((restored.recurrent.input_size, restored.recurrent.hidden_size), (1, 64))
        self.assertFalse(restored.training)
        self.assertEqual(transform, TargetTransform(**row["target_transform"]))
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], tensor, rtol=0, atol=0)
        saved["config"]["seed"] = -1
        torch.save(saved, path)
        row["checkpoint_sha256"] = sha256(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Checkpoint configuration"):
            restore_checkpoint(self.root, row, self.manifest)

    def test_unauthorized_cli_and_verification_mode_never_load_test(self):
        with patch.object(evaluator, "load_sequence_split") as load, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                evaluator.main([])
            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.manifest))
        with (patch.object(evaluator, "ROOT", self.root), patch.object(evaluator, "MANIFEST_PATH", path),
              patch.object(evaluator, "load_sequence_split") as load, patch.object(evaluator, "restore_checkpoint") as restore,
              redirect_stdout(StringIO())):
            evaluator.main(["--verify-manifest"])
        self.assertEqual(restore.call_count, 30)
        load.assert_not_called()

    def test_laponly_residual_reconstruction_and_linear_fit_are_test_safe(self):
        estimator = Mock()
        estimator.fit.return_value = estimator
        estimator.predict.return_value = self.test.y - 0.75
        restored = {row["experiment_id"]: (FirstFeature(), TargetTransform(**row["target_transform"]))
                    for row in self.manifest["models"]}
        with (patch.object(evaluator, "LinearRegression", return_value=estimator),
              patch.object(TargetTransform, "fit", side_effect=AssertionError("Should not refit target normalization"))):
            reference, metrics, predictions = evaluator.evaluate_predictions(
                self.manifest, self.metadata, restored, self.train, self.test, torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "train requires only"):
                evaluator.fit_linear_reference(self.test)
        estimator.fit.assert_called_once()
        np.testing.assert_array_equal(estimator.fit.call_args.args[0], self.train.X.reshape(4, -1))
        np.testing.assert_array_equal(estimator.fit.call_args.args[1], self.train.y)
        row = predictions.loc[predictions["experiment_id"].eq("ABL_LSTM_LAPONLY_S42")]
        np.testing.assert_allclose(row[PREDICTED], self.test.lap_time_history[:, -1] + 0.5)
        actual = reference.assign(**{PREDICTED: self.test.y - 0.5})
        different = actual.copy()
        different.loc[0, "Driver"] = "MISSING"
        with self.assertRaisesRegex(ValueError, "Test target identifiers differ"):
            align_predictions(reference, different, "test")
        with self.assertRaisesRegex(ValueError, "Observed lap times differ"):
            align_predictions(reference, actual.assign(**{ACTUAL: self.test.y + 0.1}), "test")
        self.assertEqual(len(metrics), 33)

    def test_metrics_average_seed_errors_and_render_nine_figures_in_memory(self):
        restored = {}
        for row in self.manifest["models"]:
            # Two seeds predict on opposite sides of the outcome. The third predicts exactly.
            transform = TargetTransform(row["prediction_mode"], {42: 0., 123: 0.5, 2026: 1.}[row["seed"]], 0.25)
            restored[row["experiment_id"]] = FirstFeature(), transform
        ref, metrics, pred = evaluator.evaluate_predictions(
            self.manifest, self.metadata, restored, self.train, self.test, torch.device("cpu"))
        tables = evaluator.summarize_test(ref, metrics, pred, self.manifest)
        primary = tables["configuration_summary"].set_index("configuration").loc[PRIMARY]
        self.assertAlmostEqual(primary["mean_mae_seconds"], 1 / 3)
        self.assertAlmostEqual(primary["std_mae_seconds"], np.std([0., 0.5, 0.5], ddof=1))
        self.assertAlmostEqual(primary["std_r2"], np.std([0.8, 1., 0.8], ddof=1))
        pair = tables["paired_race_bootstrap"].set_index("configuration").loc[PRIMARY]
        self.assertEqual(pair["comparison_role"], "primary")
        self.assertAlmostEqual(pair["mean_mae_difference_seconds"], -2 / 3)
        self.assertEqual(len(tables["mae_by_driver"]), 26)
        rendered = []

        def draw(figure, path, dpi):
            self.assertEqual(dpi, 300)
            figure.canvas.draw()
            rendered.append(path.name)

        with patch.object(Figure, "savefig", autospec=True, side_effect=draw):
            make_figures(self.root, tables)
        self.assertEqual(len(set(rendered)), 9)
        self.assertEqual(list(self.root.glob("*.png")), [])

    def test_output_isolation_and_existing_final_outputs_prevent_loading(self):
        results = self.root / "results"
        figures = self.root / "figures"
        results.mkdir()
        figures.mkdir()
        sentinel = results / "baseline_metrics.csv"
        sentinel.write_text("archived")
        with patch("src.final_test_plots.make_figures"):
            evaluator.publish({"summary": pd.DataFrame({"x": [1]})}, {"fixture": True},
                              results / "final_test", figures / "final_test")
        self.assertEqual(sentinel.read_text(), "archived")
        with patch.object(evaluator, "load_sequence_split") as load:
            with self.assertRaisesRegex(ValueError, "already exist"):
                evaluator.run_authorized({}, {}, {}, self.root, torch.device("cpu"), "fixture")
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
