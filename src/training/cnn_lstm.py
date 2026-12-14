"""Nedensel, tek hedefli CNN–LSTM."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from pilot_cnn import PilotCNN, pool_features


class SleepCNNLSTM(nn.Module):
    def __init__(self, cnn: PilotCNN, hidden_size=32, dropout=0.15):
        super().__init__()
        self.encoder = cnn.features.requires_grad_(False)
        self.lstm = nn.LSTM(48, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 5))
        self.encoder.eval()
        self.update_mode = "frozen"

    def configure_encoder(self, mode):
        if mode not in ("frozen", "partial", "full"):
            raise ValueError("Geçersiz encoder eğitim modu.")
        self.update_mode = mode
        self.encoder.requires_grad_(mode == "full")
        if mode == "partial":
            # The last convolution can adapt while the pretrained BN stays fixed.
            convolutions = [layer for layer in self.encoder if isinstance(layer, nn.Conv1d)]
            convolutions[-1].requires_grad_(True)
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.update_mode != "full":
            self.encoder.eval()
        return self

    def encode(self, x):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.update_mode != "frozen"):
            return pool_features(self.encoder(x))

    def classify(self, features, mask):
        lengths = mask.sum(dim=1)
        steps = torch.arange(mask.shape[1], device=mask.device)
        # Move the valid suffix to the front; packed sequences skip the remaining padding.
        order = (steps + (mask.shape[1] - lengths[:, None])) % mask.shape[1]
        packed = pack_padded_sequence(features.gather(1, order[..., None].expand_as(features)),
                                      lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.head(hidden[-1])

    def forward(self, x, mask):
        if x.ndim != 4 or tuple(x.shape[-2:]) != (1, 3000) or x.shape[:2] != mask.shape:
            raise ValueError("Beklenen giriş (N, T, 1, 3000) ve maske (N, T).")
        # Padding must never participate in BatchNorm statistics.
        encoded = self.encode(x[mask])
        features = encoded.new_zeros((*mask.shape, 48))
        features[mask] = encoded
        return self.classify(features, mask)
