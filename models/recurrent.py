"""Shared regression head for the recurrent forecasters."""

from torch import nn


class RecurrentRegressor(nn.Module):
    def __init__(self, recurrent, hidden_size, dropout):
        super().__init__()
        self.recurrent = recurrent
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, histories):
        outputs, _ = self.recurrent(histories)
        return self.head(self.dropout(outputs[:, -1, :])).squeeze(-1)
