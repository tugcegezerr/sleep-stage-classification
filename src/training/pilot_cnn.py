"""Kompakt, tek epoch, tek EEG kanallı pilot CNN."""
import torch
from torch import nn


def pool_features(x):
    return torch.cat((x.mean(dim=-1), x.amax(dim=-1)), dim=-1)


class PilotCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 12, kernel_size=31, stride=4, padding=15),
            nn.BatchNorm1d(12), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(12, 16, kernel_size=9, padding=4),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 24, kernel_size=7, padding=3),
            nn.BatchNorm1d(24), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(48, 24), nn.ReLU(), nn.Dropout(.15), nn.Linear(24, 5))

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (3000, 1):
            raise ValueError("Beklenen giriş (N, 3000, 1).")
        return self.head(self.encode(x.transpose(1, 2).contiguous()))

    def encode(self, x):
        x = self.features(x)
        return pool_features(x)

