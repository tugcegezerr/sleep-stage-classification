"""CNN–LSTM whose CNN reads several EEG channels of the same 30 s epoch.

Only the first convolution changes (in_channels = number of channels); the rest of
the architecture, pooling and causal LSTM are those of SleepCNNLSTM.
"""
import torch
from torch import nn

from cnn_lstm import SleepCNNLSTM
from pilot_cnn import PilotCNN


class MultiChannelCNN(PilotCNN):
    def __init__(self, channels):
        super().__init__()
        first = self.features[0]
        self.features[0] = nn.Conv1d(channels, first.out_channels, kernel_size=first.kernel_size,
                                     stride=first.stride, padding=first.padding)
        self.channels = channels


class MultiChannelCNNLSTM(SleepCNNLSTM):
    def __init__(self, channels, hidden_size=32, dropout=0.15):
        super().__init__(MultiChannelCNN(channels), hidden_size, dropout)
        self.channels = channels

    def forward(self, x, mask):
        if x.ndim != 4 or tuple(x.shape[-2:]) != (self.channels, 3000) or x.shape[:2] != mask.shape:
            raise ValueError(f"Beklenen giriş (N, T, {self.channels}, 3000) ve maske (N, T).")
        encoded = self.encode(x[mask])
        features = encoded.new_zeros((*mask.shape, 48))
        features[mask] = encoded
        return self.classify(features, mask)


def create_multichannel_model(base, seed, channels):
    # Same seeded scratch policy as the single-channel E06 arm.
    torch.manual_seed(seed)
    return MultiChannelCNNLSTM(channels, base["hidden_size"], base["dropout"])
