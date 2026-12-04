"""Recurrent architectures used by training and experiment validation."""

from .gru import GRURegressor
from .lstm import LSTMRegressor
from .rnn import RNNRegressor


ARCHITECTURES = {"rnn": RNNRegressor, "lstm": LSTMRegressor, "gru": GRURegressor}
