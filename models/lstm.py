"""Long short-term memory next-lap forecaster."""

from torch import nn

from .recurrent import RecurrentRegressor


class LSTMRegressor(RecurrentRegressor):
    def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.0):
        recurrent = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        super().__init__(recurrent, hidden_size, dropout)
