"""Target transforms and validation-only evaluation for recurrent forecasts."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .baseline import ABS_ERROR, ACTUAL, ERROR, PREDICTED
from .dataset import check_split_years
from .preprocess import LAP_KEY


@dataclass(frozen=True)
class TargetTransform:
    mode: str
    mean: float
    scale: float

    @classmethod
    def fit(cls, mode, train):
        check_split_years(train.target_ids["Year"], "train")
        values = cls._target(mode, train)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Target normalization requires finite training targets")
        return cls(mode, float(values.mean()), float(values.std()) or 1.0)

    @staticmethod
    def _target(mode, data):
        if mode == "direct":
            return data.y
        if mode == "residual":
            return data.y - data.lap_time_history[:, -1]
        raise ValueError(f"Unknown prediction mode {mode!r}")

    def encode(self, data):
        return (self._target(self.mode, data) - self.mean) / self.scale

    def decode(self, outputs, lap_time_history):
        seconds = np.asarray(outputs, dtype=np.float64) * self.scale + self.mean
        if self.mode == "residual":
            seconds += lap_time_history[:, -1]
        return seconds


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Validation:
    def __init__(self, data, transform, device, batch_size):
        check_split_years(data.target_ids["Year"], "validation")
        self.data = data
        self.transform = transform
        self.device = device
        self.batch_size = batch_size
        self.X = torch.as_tensor(data.X, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(transform.encode(data), dtype=torch.float32, device=device)

    @torch.inference_mode()
    def predict(self, model, loss_function=None):
        model.eval()
        outputs = []
        total_loss = torch.zeros((), device=self.device)
        synchronize(self.device)
        started = perf_counter()
        for start in range(0, len(self.y), self.batch_size):
            batch = slice(start, start + self.batch_size)
            prediction = model(self.X[batch])
            outputs.append(prediction)
            if loss_function is not None:
                total_loss += loss_function(prediction, self.y[batch]) * len(prediction)
        standardized = torch.cat(outputs)
        synchronize(self.device)
        seconds = perf_counter() - started
        predictions = self.transform.decode(standardized.cpu().numpy(), self.data.lap_time_history)
        if loss_function is not None:
            return predictions, total_loss.item() / len(self.y)
        return predictions, seconds


def validation_rows(ids, actual, predicted):
    check_split_years(ids["Year"], "validation")
    error = predicted - actual
    return ids.assign(**{ACTUAL: actual, PREDICTED: predicted, ERROR: error, ABS_ERROR: abs(error)})


def race_metrics(rows):
    return rows.groupby(["Year", "EventName"], sort=True, as_index=False).agg(
        mae_seconds=(ABS_ERROR, "mean"), n_samples=(ABS_ERROR, "size")
    )


def align_validation(reference, predictions):
    """Return predictions ordered like the reference, requiring exactly the same targets."""
    return align_predictions(reference, predictions, "validation")


def align_predictions(reference, predictions, split):
    for rows in (reference, predictions):
        check_split_years(rows["Year"], split)
        if rows[LAP_KEY].isna().any().any() or rows.duplicated(LAP_KEY).any():
            raise ValueError(f"{split.capitalize()} target identifiers must be complete and unique")
    expected = pd.MultiIndex.from_frame(reference[LAP_KEY])
    observed = pd.MultiIndex.from_frame(predictions[LAP_KEY])
    if len(expected) != len(observed) or not expected.isin(observed).all():
        raise ValueError(f"{split.capitalize()} target identifiers differ")
    aligned = predictions.set_index(LAP_KEY).reindex(expected).reset_index()
    if (not np.isfinite(reference[ACTUAL]).all()
            or not np.allclose(aligned[ACTUAL], reference[ACTUAL], rtol=0, atol=1e-9)):
        raise ValueError(f"Observed lap times differ or are nonfinite for identical {split} target identifiers")
    if not np.isfinite(aligned[PREDICTED]).all():
        raise ValueError(f"{split.capitalize()} predictions must be finite")
    return aligned
