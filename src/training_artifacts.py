"""Atomic per-experiment artifacts and random state for resuming training."""

import json
import random
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from .baseline import write_experiment_rows
from .dataset import PROCESSED_DIR
from .preprocess import ROOT


EXPERIMENTS = {
    "DL01": ("rnn", "direct"), "DL02": ("lstm", "direct"), "DL03": ("gru", "direct"),
    "DL04": ("rnn", "residual"), "DL05": ("lstm", "residual"), "DL06": ("gru", "residual"),
}
STUDY_SEEDS = (42, 123, 2026)
SEED_RUNS = {f"{case}_s{seed}": (case, seed) for seed in STUDY_SEEDS[1:] for case in EXPERIMENTS}
PHASE5_SETTINGS = {
    "hidden_size": 64, "num_layers": 1, "dropout": 0.0, "batch_size": 128,
    "learning_rate": 0.001, "epochs": 100, "patience": 10, "optimizer": "Adam", "loss": "Huber", "huber_delta": 1.0,
}
RESULTS_DIR = ROOT / "results" / "deep_learning"
SMOKE_DIR = ROOT / "results" / "deep_learning_smoke"
LOG_PATH = ROOT / "experiments" / "experiment_log.csv"
LOG_LOCK = PROCESSED_DIR / "baseline_output_lock.sqlite"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_seed_variant(config, original, experiment_id):
    case, seed = SEED_RUNS[experiment_id]
    if original.get("experiment_id") != case or original.get("seed") != STUDY_SEEDS[0]:
        raise ValueError(f"{experiment_id} requires archived seed 42 configuration {case}")
    expected = {**original, "experiment_id": experiment_id, "seed": seed}
    different = sorted(key for key in expected.keys() | config.keys()
                       if key not in config or key not in expected or config[key] != expected[key])
    if different:
        raise ValueError(f"{experiment_id} differs from its seed 42 configuration in: {', '.join(different)}")


def read_completed_history(directory, config, metrics, target_count):
    history = pd.read_csv(directory / "history.csv")
    epochs = metrics["epochs_completed"]
    best = metrics["best_epoch"]
    mae = history["validation_mae_seconds"]
    if (not isinstance(epochs, int) or not 1 <= epochs <= config["epochs"]
            or history["epoch"].tolist() != list(range(1, epochs + 1))
            or not np.isfinite(mae).all() or history.loc[mae.idxmin(), "epoch"] != best
            or config["validation_samples"] != target_count or metrics["n_samples"] != target_count
            or not (epochs == config["epochs"] or history["early_stopping_counter"].iloc[-1] >= config["patience"])):
        raise ValueError(f"{directory.name} has inconsistent or incomplete training history")
    return history


@contextmanager
def atomic_output(path):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        yield staged
        staged.replace(path)


def save_json(path, data):
    with atomic_output(path) as staged:
        staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_frame(path, frame):
    with atomic_output(path) as staged:
        frame.to_csv(staged, index=False)


def save_checkpoint(path, state):
    with atomic_output(path) as staged:
        torch.save(state, staged)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@contextmanager
def output_lock(path, timeout=0):
    with closing(sqlite3.connect(path, timeout=timeout)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        yield


def seed_randomness(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def capture_rng(device):
    numpy_state = list(np.random.get_state())
    numpy_state[1] = numpy_state[1].tolist()
    return {
        "python": random.getstate(), "numpy": numpy_state, "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    numpy_state = list(state["numpy"])
    numpy_state[1] = np.asarray(numpy_state[1], dtype=np.uint32)
    np.random.set_state(tuple(numpy_state))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def export_epoch(directory, state, update_best=True):
    if state["history"]:
        save_frame(directory / "history.csv", pd.DataFrame(state["history"]))
    if update_best and state["best"] is not None:
        save_checkpoint(directory / "best.pt", {
            "config": state["config"], "target_transform": state["target_transform"], **state["best"],
        })


def record_experiment(config, metrics):
    experiment_id = config["experiment_id"]
    fields = ("architecture", "prediction_mode", "sequence_length", "target_history_length", "input_size",
              "hidden_size", "num_layers", "dropout", "batch_size", "learning_rate", "seed", "device", "device_name")
    row = {
        "experiment_id": experiment_id, "model": config["architecture"], **{field: config[field] for field in fields},
        "epochs": config["epochs"], "parameter_count": config["parameter_count"],
        "epochs_completed": metrics["epochs_completed"], "best_epoch": metrics["best_epoch"],
        "stop_reason": metrics["stop_reason"],
        "training_time": metrics["training_time_seconds"], "validation_mae": metrics["mae_seconds"],
        "validation_rmse": metrics["rmse_seconds"], "validation_r2": metrics["r2"],
        "n_validation_targets": metrics["n_samples"], "inference_time_seconds": metrics["inference_time_seconds"],
        "checkpoint_path": metrics["checkpoint_path"],
        "notes": f"Train 2022-2023, validation 2024, stopped by {metrics['stop_reason']}",
    }
    # Baseline evaluation takes the same lock while updating the shared CSV.
    with output_lock(LOG_LOCK, timeout=30):
        write_experiment_rows(LOG_PATH, {experiment_id: row})
