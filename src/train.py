"""Train one recurrent forecaster on 2022-2023 and validate on 2024."""

import argparse
import json
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import PureWindowsPath
from time import perf_counter

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from models import ARCHITECTURES

from .baseline import load_baseline_splits, regression_metrics
from .dataset import (
    PROCESSED_DIR, SequenceSplit, add_sequence_arguments, check_split_years, sequence_directory, sequence_lengths,
    split_digest,
)
from .hidden_size_study import CAPACITY_RUNS, RESULTS_DIR as CAPACITY_RESULTS_DIR
from .hidden_size_study import expected_run as expected_capacity_run
from .hidden_size_study import reference_id, verify_capacity_variant
from .feature_ablation import ABLATION_RUNS, RESULTS_DIR as ABLATION_RESULTS_DIR
from .feature_ablation import expected_run as expected_ablation_run
from .feature_ablation import feature_selection, select_features, verify_ablation_variant
from .preprocess import ROOT
from .recurrent_evaluation import TargetTransform, Validation, race_metrics, synchronize, validation_rows
from .sequence_length_data import RESULTS_DIR as LENGTH_RESULTS_DIR
from .sequence_length_data import SEQUENCE_RUNS, expected_run, load_common_length
from .training_artifacts import (
    EXPERIMENTS, RESULTS_DIR, SEED_RUNS, SMOKE_DIR, capture_rng, export_epoch, load_checkpoint, output_lock,
    read_json, record_experiment, restore_rng, save_checkpoint, save_frame, save_json, seed_randomness,
    verify_seed_variant,
)


SMOKE_SIZES = (2048, 1024)


@dataclass(frozen=True)
class TrainConfig:
    experiment_id: str
    architecture: str
    prediction_mode: str
    sequence_length: int = 5
    target_history_length: int | None = None
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.0
    batch_size: int = 128
    learning_rate: float = 0.001
    epochs: int = 100
    patience: int = 10
    seed: int = 42
    device: str = "cuda"
    smoke: bool = False

    def validate(self):
        identifier = self.experiment_id
        if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", identifier)
                or PureWindowsPath(identifier).is_reserved() or identifier.lower().startswith("baseline_")):
            raise ValueError("Invalid experiment ID. Use letters, digits, hyphens or underscores and a distinct name.")
        canonical = identifier.upper()
        if canonical in EXPERIMENTS and (
            identifier != canonical or EXPERIMENTS[canonical] != (self.architecture, self.prediction_mode)
        ):
            raise ValueError(f"Use {canonical} for its assigned architecture and mode {EXPERIMENTS[canonical]}")
        seed_identifier = canonical.replace("_S", "_s")
        if seed_identifier in SEED_RUNS:
            case, seed = SEED_RUNS[seed_identifier]
            architecture, mode = EXPERIMENTS[case]
            if (identifier, self.architecture, self.prediction_mode, self.seed) != (
                seed_identifier, architecture, mode, seed
            ):
                raise ValueError(f"Use {seed_identifier} with {architecture}, {mode}, and seed {seed}")
        if self.architecture not in ARCHITECTURES or self.prediction_mode not in ("direct", "residual"):
            raise ValueError("Unknown architecture or prediction mode")
        if min(self.hidden_size, self.num_layers, self.batch_size, self.epochs, self.patience) < 1:
            raise ValueError("Hidden size, layers, batch size, epochs and patience must be positive")
        if not 0 <= self.dropout < 1 or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Dropout must be in [0, 1) and learning rate must be finite and positive")
        if not 0 <= self.seed < 2**32 or (self.smoke and self.epochs > 2):
            raise ValueError("Seed must be an unsigned 32-bit integer and smoke tests can use at most two epochs")
        length, cohort = sequence_lengths(self.sequence_length, self.target_history_length)
        study_prefix = canonical.split("_", 1)[0]
        study_configs = {"SEQ": expected_run, "CAP": expected_capacity_run, "ABL": expected_ablation_run}
        if "_" in canonical and study_prefix in study_configs:
            expected = study_configs[study_prefix](identifier)
            actual = {**asdict(self), "target_history_length": cohort}
            excluded = {"device", "epochs", "smoke"} if self.smoke else {"device"}
            different = [key for key in actual if key in expected and key not in excluded and actual[key] != expected[key]]
            if not self.smoke and "device" in expected and self.device not in ("cuda", expected["device"]):
                different.append("device")
            if different:
                raise ValueError(f"{identifier} differs from the controlled design in: {', '.join(different)}")
        return length, cohort


def resolve_device(requested):
    device = torch.device(requested)
    if device.type == "cpu" and device.index is None:
        return device
    if device.type != "cuda":
        raise ValueError("Select cpu, cuda, or cuda:<index>")
    if not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable. Verify the PyTorch build and NVIDIA driver.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable")
    return torch.device("cuda", index)


def sample_split(data, size, seed):
    generator = np.random.default_rng(seed)
    rows = np.sort(generator.choice(len(data.y), min(size, len(data.y)), replace=False))
    return SequenceSplit(data.X[rows], data.y[rows], data.target_ids.iloc[rows].reset_index(drop=True),
                         data.lap_time_history[rows])


def train_epoch(model, optimizer, loss_function, X, y, device, batch_size, description):
    model.train()
    total_loss = torch.zeros((), device=device)
    synchronize(device)
    started = perf_counter()
    order = torch.randperm(len(y), device=device)
    with tqdm(order.split(batch_size), desc=description, unit="batch", file=sys.stdout) as batches:
        for rows in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(X[rows]), y[rows])
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(rows)
    synchronize(device)
    seconds = perf_counter() - started
    return total_loss.item() / len(y), seconds


def start_or_resume(directory, config, transform, model, optimizer, device, resume):
    path = directory / "latest.pt"
    if ((config["experiment_id"] in SEED_RUNS or config["experiment_id"] in SEQUENCE_RUNS
         or config["experiment_id"] in CAPACITY_RUNS or config["experiment_id"] in ABLATION_RUNS)
            and not config["smoke"]
            and (directory / "metrics.json").is_file()):
        raise ValueError(f"Experiment already completed in {directory}")
    if resume:
        if not path.is_file():
            raise ValueError(f"No checkpoint to resume in {directory}")
        state = load_checkpoint(path)
        if state["config"] != config or state["target_transform"] != asdict(transform):
            raise ValueError("Resume requires the same configuration, environment, and dataset")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        restore_rng(state["rng"], device)
        save_json(directory / "config.json", config)
        export_epoch(directory, state)
        return state
    if path.exists() or (directory / "config.json").exists():
        raise ValueError(f"Experiment already exists in {directory}. Use --resume with the original options.")
    state = {
        "config": config, "target_transform": asdict(transform), "epoch": 0, "early_stopping_counter": 0,
        "history": [], "best": None, "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(), "rng": capture_rng(device),
    }
    save_checkpoint(path, state)
    save_json(directory / "config.json", config)
    return state


def log_epoch(config, row, best, estimated_seconds):
    print(
        f"{config['experiment_id']} {config['architecture'].upper()} | Epoch {row['epoch']}/{config['epochs']} | "
        f"train loss {row['training_loss']:.5f} | validation loss {row['validation_loss']:.5f} | "
        f"validation MAE {row['validation_mae_seconds']:.5f} s | "
        f"validation RMSE {row['validation_rmse_seconds']:.5f} s | best MAE {best:.5f} s | "
        f"early stopping {row['early_stopping_counter']}/{config['patience']} | "
        f"epoch {row['epoch_seconds']:.2f} s | ETA {estimated_seconds:.1f} s",
        flush=True,
    )


def finish_experiment(directory, state, model, validation):
    config = state["config"]
    path = directory / "best.pt"
    best = load_checkpoint(path)
    model.load_state_dict(best["model_state"])
    predicted, inference_seconds = validation.predict(model)
    data = validation.data
    metrics = {
        **regression_metrics(data.y, predicted), "experiment_id": config["experiment_id"],
        "epochs_completed": state["epoch"], "best_epoch": best["epoch"],
        "stop_reason": ("patience" if state["early_stopping_counter"] >= config["patience"] else "epoch_budget"),
        "training_time_seconds": sum(row["epoch_seconds"] for row in state["history"]),
        "inference_time_seconds": inference_seconds,
        "checkpoint_path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(),
    }
    predictions = validation_rows(data.target_ids, data.y, predicted)
    save_frame(directory / "validation_predictions.csv", predictions)
    save_frame(directory / "validation_mae_by_race.csv", race_metrics(predictions))
    if not config["smoke"]:
        record_experiment(config, metrics)
    save_json(directory / "metrics.json", metrics)
    print(f"{config['experiment_id']} finished at epoch {state['epoch']} ({metrics['stop_reason']}). "
          f"Best epoch {best['epoch']}, validation MAE {metrics['mae_seconds']:.5f} s.", flush=True)
    return metrics


def run_experiment(options, train, validation, feature_names, directory, resume=False):
    length, cohort = options.validate()
    device = resolve_device(options.device)
    feature_config = {}
    if options.experiment_id in ABLATION_RUNS:
        _, feature_set, _ = ABLATION_RUNS[options.experiment_id]
        selection = feature_selection(feature_names, feature_set)
        feature_config = {"feature_selection": selection, "source_feature_names": feature_names,
                          "source_train_digest": split_digest(train),
                          "source_validation_digest": split_digest(validation)}
        train = select_features(train, feature_names, selection)
        validation = select_features(validation, feature_names, selection)
        feature_names = selection["selected_features"]
    if (options.experiment_id in SEQUENCE_RUNS and not options.smoke
            and str(device) != expected_run(options.experiment_id)["device"]):
        raise ValueError("Sequence-length experiments require cuda:0")
    input_size = len(feature_names)
    for name, data in (("train", train), ("validation", validation)):
        check_split_years(data.target_ids["Year"], name)
        if not len(data.y) or data.X.shape != (len(data.y), length, input_size) or not input_size:
            raise ValueError(f"{name} arrays do not match preprocessing feature and history dimensions")
    if options.smoke:
        train = sample_split(train, SMOKE_SIZES[0], options.seed)
        validation = sample_split(validation, SMOKE_SIZES[1], options.seed + 1)

    seed_randomness(options.seed)
    model = ARCHITECTURES[options.architecture](input_size, options.hidden_size, options.num_layers, options.dropout)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options.learning_rate)
    loss_function = nn.HuberLoss(delta=1.0)
    config = {
        **feature_config,
        **asdict(options), "target_history_length": cohort, "input_size": input_size, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "python_version": sys.version.split()[0], "torch_version": str(torch.__version__),
        "numpy_version": np.__version__, "cuda_version": torch.version.cuda,
        "feature_names": feature_names, "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_samples": len(train.y), "validation_samples": len(validation.y),
        "train_digest": split_digest(train), "validation_digest": split_digest(validation),
        "optimizer": "Adam", "loss": "Huber", "huber_delta": 1.0,
    }
    if not options.smoke and options.experiment_id in SEED_RUNS:
        original, _ = SEED_RUNS[options.experiment_id]
        verify_seed_variant(config, read_json(directory.parent / original / "config.json"), options.experiment_id)
    if not options.smoke and options.experiment_id in CAPACITY_RUNS:
        original = reference_id(options.architecture, options.seed)
        archived = read_json(RESULTS_DIR / original / "config.json")
        verify_capacity_variant(config, archived, options.experiment_id, config["parameter_count"])
    if not options.smoke and options.experiment_id in ABLATION_RUNS:
        archived = read_json(RESULTS_DIR / reference_id(options.architecture, options.seed) / "config.json")
        fingerprints = {key: config[key] for key in ("train_digest", "validation_digest")}
        verify_ablation_variant(config, archived, options.experiment_id, selection, fingerprints, config["parameter_count"])
    transform = TargetTransform.fit(options.prediction_mode, train)
    evaluator = Validation(validation, transform, device, options.batch_size)
    X = torch.as_tensor(train.X, dtype=torch.float32, device=device)
    y = torch.as_tensor(transform.encode(train), dtype=torch.float32, device=device)
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / "latest.pt"
    with output_lock(directory / "run.sqlite"):
        try:
            state = start_or_resume(directory, config, transform, model, optimizer, device, resume)
            print(f"{options.experiment_id} on {config['device_name']} | {config['parameter_count']:,} parameters | "
                  f"{len(train.y):,} training and {len(validation.y):,} validation examples", flush=True)
            for epoch in range(state["epoch"] + 1, options.epochs + 1):
                if state["early_stopping_counter"] >= options.patience:
                    break
                started = perf_counter()
                description = f"{options.experiment_id} {options.architecture.upper()} {epoch}/{options.epochs}"
                train_loss, train_seconds = train_epoch(
                    model, optimizer, loss_function, X, y, device, options.batch_size, description,
                )
                predictions, validation_loss = evaluator.predict(model, loss_function)
                metrics = regression_metrics(validation.y, predictions)
                mae = metrics["mae_seconds"]
                if not np.isfinite([train_loss, validation_loss, mae, metrics["rmse_seconds"]]).all():
                    raise ValueError("Loss or metrics became nonfinite. The last valid checkpoint is preserved.")
                improved = state["best"] is None or mae < state["best"]["validation_mae_seconds"]
                if improved:
                    state["best"] = {"epoch": epoch, "validation_mae_seconds": mae,
                                     "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                counter = 0 if improved else state["early_stopping_counter"] + 1
                row = {
                    "epoch": epoch, "training_loss": train_loss, "validation_loss": validation_loss,
                    "validation_mae_seconds": mae, "validation_rmse_seconds": metrics["rmse_seconds"],
                    "best_validation_mae_seconds": state["best"]["validation_mae_seconds"],
                    "early_stopping_counter": counter, "training_seconds": train_seconds,
                    "epoch_seconds": perf_counter() - started,
                }
                state["history"].append(row)
                state.update(epoch=epoch, early_stopping_counter=counter, model_state=model.state_dict(),
                             optimizer_state=optimizer.state_dict(), rng=capture_rng(device))
                save_checkpoint(latest, state)
                export_epoch(directory, state, update_best=improved)
                remaining = 0 if counter >= options.patience else options.epochs - epoch
                average_seconds = sum(item["epoch_seconds"] for item in state["history"]) / epoch
                log_epoch(config, row, state["best"]["validation_mae_seconds"], average_seconds * remaining)
            return finish_experiment(directory, state, model, evaluator)
        except KeyboardInterrupt:
            if latest.is_file():
                state = load_checkpoint(latest)
                export_epoch(directory, state)
                print(f"Interrupted. Saved through epoch {state['epoch']}. Repeat the command with --resume.", flush=True)
            else:
                print("Interrupted before the first checkpoint. Repeat the original command.", flush=True)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--architecture", required=True, choices=ARCHITECTURES)
    parser.add_argument("--prediction-mode", required=True, choices=("direct", "residual"))
    add_sequence_arguments(parser)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, help="Maximum epochs (100 by default, 2 for smoke tests)")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Use small subsets and isolated outputs")
    parser.add_argument("--resume", action="store_true", help="Restore the latest completed epoch")
    args = parser.parse_args(argv)
    resume = vars(args).pop("resume")
    if args.epochs is None:
        args.epochs = 2 if args.smoke else 100
    options = TrainConfig(**vars(args))
    try:
        length, cohort = options.validate()
        if options.experiment_id in SEQUENCE_RUNS:
            splits, metadata = load_common_length(PROCESSED_DIR, length)
            train, validation = splits["train"], splits["validation"]
            root = LENGTH_RESULTS_DIR / "runs"
        else:
            directory = sequence_directory(PROCESSED_DIR, length, cohort)
            train, validation = load_baseline_splits(PROCESSED_DIR, length, cohort)
            metadata = json.loads((directory / "preprocessing.json").read_text(encoding="utf-8"))
            root = CAPACITY_RESULTS_DIR / "runs" if options.experiment_id in CAPACITY_RUNS else RESULTS_DIR
            if options.experiment_id in ABLATION_RUNS:
                root = ABLATION_RESULTS_DIR / "runs"
        if args.smoke:
            root = SMOKE_DIR
        run_experiment(options, train, validation, metadata["feature_names"], root / options.experiment_id, resume)
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
