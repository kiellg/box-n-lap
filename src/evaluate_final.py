"""Run the frozen evaluation only with explicit authorization to read the 2025 split."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression

from .baseline import ABS_ERROR, ACTUAL, ERROR, PREDICTED, predict_moving_average, predict_persistence, regression_metrics
from .compare_seeds import RACE_KEY, bootstrap_race_differences, summarize_seeds
from .dataset import check_split_years, load_sequence_split, split_digest
from .feature_ablation import feature_selection, select_features
from .final_manifest import MANIFEST_PATH, METADATA_PATH, restore_checkpoint, sha256, verify_manifest
from .preprocess import LAP_KEY, ROOT
from .recurrent_evaluation import align_predictions, synchronize
from .train import resolve_device
from .training_artifacts import save_frame, save_json


@torch.inference_mode()
def predict_checkpoint(model, transform, features, lap_time_history, device, batch_size):
    X = torch.as_tensor(features, dtype=torch.float32, device=device)
    model.to(device).eval()
    synchronize(device)
    started = perf_counter()
    standardized = torch.cat([model(batch) for batch in X.split(batch_size)])
    synchronize(device)
    seconds = perf_counter() - started
    return transform.decode(standardized.cpu().numpy(), lap_time_history), seconds


def fit_linear_reference(train):
    check_split_years(train.target_ids["Year"], "train")
    return LinearRegression().fit(train.X.reshape(len(train.y), -1), train.y)


def evaluate_predictions(manifest, metadata, restored, train, test, device):
    check_split_years(test.target_ids["Year"], "test")
    estimator = fit_linear_reference(train)
    reference = test.target_ids.assign(**{ACTUAL: test.y})
    features = metadata["feature_names"]
    original = test.X
    short = select_features(test, features, feature_selection(features, "LAPONLY")).X
    prediction_rows = []
    metric_rows = []

    def add(row, predicted, seconds):
        aligned = align_predictions(reference, reference.assign(**{PREDICTED: predicted}), "test")
        error = aligned[PREDICTED].to_numpy() - test.y
        labels = {key: row[key] for key in ("configuration", "experiment_id", "architecture", "prediction_mode",
                                            "feature_set", "hidden_size", "seed", "parameter_count", "device")}
        prediction_rows.append(aligned.assign(**labels, **{ERROR: error, ABS_ERROR: abs(error)}))
        metric_rows.append({**labels, **regression_metrics(test.y, aligned[PREDICTED]), "inference_seconds": seconds,
                            "validation_mae_seconds": row["validation_mae_seconds"]})

    baselines = {
        "persistence": (predict_persistence, test.lap_time_history, 0),
        "moving_average": (predict_moving_average, test.lap_time_history, 0),
        "linear_regression": (estimator.predict, original.reshape(len(test.y), -1), original.shape[1] * original.shape[2] + 1),
    }
    for baseline in manifest["baselines"]:
        name = baseline["configuration"]
        predict, inputs, params = baselines[name]
        started = perf_counter()
        predicted = predict(inputs)
        add({**baseline, "experiment_id": name, "architecture": "baseline", "prediction_mode": "baseline",
             "hidden_size": 0, "seed": None, "feature_set": "BASELINE", "parameter_count": params, "device": "cpu"},
            predicted, perf_counter() - started)
    for row in manifest["models"]:
        model, transform = restored[row["experiment_id"]]
        X = short if row["feature_set"] == "LAPONLY" else original
        predicted, seconds = predict_checkpoint(model, transform, X, test.lap_time_history, device, row["batch_size"])
        add({**row, "device": str(device)}, predicted, seconds)
        model.to("cpu")
    return reference, pd.DataFrame(metric_rows), pd.concat(prediction_rows, ignore_index=True)


def summarize_test(reference, seed_metrics, predictions, protocol):
    persistence = seed_metrics.loc[seed_metrics["configuration"].eq("persistence"), "mae_seconds"].item()
    # summarize_seeds also supports training-time columns, which are undefined for this inference-only run.
    summary = summarize_seeds(seed_metrics.assign(training_time_seconds=np.nan, epochs_completed=1), persistence,
                              extra_groups=("feature_set", "hidden_size"))
    additional_metrics = seed_metrics.groupby("configuration", sort=False).agg(
        mean_inference_seconds=("inference_seconds", "mean"),
        mean_validation_mae_seconds=("validation_mae_seconds", "mean"),
        std_r2=("r2", "std"),
    )
    summary = summary.drop(columns=["mean_training_time_seconds", "mean_time_per_epoch_seconds"])
    summary = summary.join(additional_metrics, on="configuration")
    summary["test_minus_validation_mae_seconds"] = summary["mean_mae_seconds"] - summary["mean_validation_mae_seconds"]
    baseline_rows = summary["architecture"].eq("baseline")
    summary.loc[baseline_rows, "seed_count"] = 0
    summary["seeds_beating_persistence"] = summary["seeds_beating_persistence"].astype("Int64")
    summary.loc[baseline_rows, "seeds_beating_persistence"] = pd.NA

    # Verify and pair each individual run before averaging its absolute errors by configuration.
    errors = {}
    keys = [*LAP_KEY, ACTUAL, PREDICTED]
    expected = set(zip(seed_metrics["experiment_id"], seed_metrics["configuration"]))
    observed = set(zip(predictions["experiment_id"], predictions["configuration"]))
    if observed != expected or seed_metrics["experiment_id"].duplicated().any():
        raise ValueError("Test predictions and experiment metrics identify different runs")
    for (_, configuration), rows in predictions.groupby(["experiment_id", "configuration"], sort=False):
        aligned = align_predictions(reference, rows[keys], "test")
        errors.setdefault(configuration, []).append(np.abs(aligned[PREDICTED].to_numpy() - reference[ACTUAL].to_numpy()))
    lap_errors = reference[LAP_KEY].assign(**{name: np.mean(values, axis=0) for name, values in errors.items()})

    def by_group(group):
        groups = lap_errors.groupby(group, sort=True)
        return groups.mean(numeric_only=True)[list(errors)].assign(n_samples=groups.size())

    per_race = by_group(RACE_KEY)
    per_driver = by_group(["Year", "Driver"])
    contrasts = [name for name in errors if name != "persistence"]
    differences = per_race[contrasts].subtract(per_race["persistence"], axis=0).to_numpy()
    counts = per_race["n_samples"].to_numpy()
    settings = protocol["bootstrap"]
    point, lower, upper = bootstrap_race_differences(differences, counts, settings["replicates"], settings["seed"])
    primary = protocol["primary_comparison"]["configuration"]
    paired = pd.DataFrame({
        "configuration": contrasts, "reference_configuration": "persistence",
        "comparison_role": ["primary" if name == primary else "secondary" for name in contrasts],
        "mean_mae_difference_seconds": point, "ci95_lower_seconds": lower, "ci95_upper_seconds": upper,
        "n_grands_prix": len(counts), "n_samples": counts.sum(), "bootstrap_replicates": settings["replicates"],
        "bootstrap_seed": settings["seed"],
    })
    return {
        "configuration_summary": summary, "seed_metrics": seed_metrics, "test_predictions": predictions,
        "paired_race_bootstrap": paired,
        "mae_by_grand_prix": per_race.reset_index().melt(id_vars=[*RACE_KEY, "n_samples"],
                                                       var_name="configuration", value_name="mae_seconds"),
        "mae_by_driver": per_driver.reset_index().melt(id_vars=["Year", "Driver", "n_samples"],
                                                      var_name="configuration", value_name="mae_seconds"),
    }


def require_fresh_outputs(results, figures):
    if results.exists() or figures.exists():
        raise ValueError("Final output directories already exist. Preserve the original evaluation outputs.")


def publish(tables, provenance, results, figures):
    from .final_test_plots import make_figures

    require_fresh_outputs(results, figures)
    with TemporaryDirectory(dir=results.parent) as table_temp, TemporaryDirectory(dir=figures.parent) as figure_temp:
        staged_results = Path(table_temp) / results.name
        staged_figures = Path(figure_temp) / figures.name
        staged_results.mkdir()
        staged_figures.mkdir()
        for name, table in tables.items():
            save_frame(staged_results / f"{name}.csv", table)
        save_json(staged_results / "evaluation.json", provenance)
        make_figures(staged_figures, tables)
        require_fresh_outputs(results, figures)
        staged_figures.rename(figures)
        try:
            staged_results.rename(results)
        except OSError:
            figures.rename(staged_figures)
            raise


def run_authorized(manifest, metadata, restored, root, device, manifest_digest):
    results = root / "results" / "final_test"
    figures = root / "figures" / "final_test"
    require_fresh_outputs(results, figures)
    sequence_dir = (root / METADATA_PATH).parent
    train = load_sequence_split(sequence_dir, "train")
    if split_digest(train) != manifest["train_digest"]:
        raise ValueError("Training sequence fingerprint differs from the frozen manifest")
    test = load_sequence_split(sequence_dir, "test")
    expected = metadata["splits"]["test"]
    if (len(test.y) != manifest["cohort"]["test_targets"] or list(test.X.shape) != expected["X_shape"]
            or list(test.y.shape) != expected["y_shape"]
            or not all(np.isfinite(values).all() for values in (test.X, test.y, test.lap_time_history))):
        raise ValueError("Test sequences differ from the frozen cohort dimensions or contain nonfinite values")
    reference, seed_metrics, predictions = evaluate_predictions(manifest, metadata, restored, train, test, device)
    tables = summarize_test(reference, seed_metrics, predictions, manifest)
    publish(tables, {"manifest_sha256": manifest_digest, "test_sequence_digest": split_digest(test),
                     "test_targets": len(test.y), "neural_inference_device": str(device),
                     "neural_inference_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                     "torch_version": str(torch.__version__),
                     "bootstrap": manifest["bootstrap"], "primary_comparison": manifest["primary_comparison"]},
            results, figures)
    return tables["configuration_summary"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-manifest", action="store_true", help="Check metadata and checkpoints without opening test data")
    mode.add_argument("--confirm-test-evaluation", action="store_true", help="Authorize loading the real held-out 2025 arrays")
    parser.add_argument("--device", default="cpu", help="Inference device for an authorized evaluation")
    args = parser.parse_args(argv)
    try:
        if args.confirm_test_evaluation:
            require_fresh_outputs(ROOT / "results" / "final_test", ROOT / "figures" / "final_test")
        manifest_blob = MANIFEST_PATH.read_bytes()
        manifest = json.loads(manifest_blob)
        metadata = verify_manifest(manifest, ROOT)
        restored = {row["experiment_id"]: restore_checkpoint(ROOT, row, manifest) for row in manifest["models"]}
        if args.confirm_test_evaluation:
            summary = run_authorized(manifest, metadata, restored, ROOT, resolve_device(args.device), sha256(manifest_blob))
            print(summary.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
        else:
            print(f"Verified {len(restored)} frozen checkpoints and preprocessing metadata. Test arrays remain unopened.")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f"Final evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
