"""Exact band-level SHAP for one causal CNN-LSTM input (shared by the batch analysis and the Streamlit demo).

Players are six EEG bands. Removing a band zeroes its Fourier coefficients in every available context epoch
before standardisation (content below 0.5 Hz is always kept). All 2^6 = 64 coalitions are evaluated, so the
Shapley values are exact and sum to f(all bands) - f(no bands).
"""
from math import factorial

import numpy as np
import torch

LABELS = ["W", "N1", "N2", "N3", "REM"]
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30),
         "gamma": (30, 50.1)}
BAND_LABELS = {"delta": "delta 0,5–4 Hz", "theta": "theta 4–8 Hz", "alpha": "alfa 8–12 Hz",
               "sigma": "sigma 12–15 Hz", "beta": "beta 15–30 Hz", "gamma": "gama 30–50 Hz"}
N = len(BANDS)
MASKS = np.array([[(c >> i) & 1 for i in range(N)] for c in range(2 ** N)], dtype=bool)
_FREQ = np.fft.rfftfreq(3000, 1 / 100)
_BINS = np.stack([(_FREQ >= lo) & (_FREQ < hi) for lo, hi in BANDS.values()])
KEEP = np.ones((len(MASKS), len(_FREQ)), dtype=np.float32)
for _c, _m in enumerate(MASKS):
    for _b in range(N):
        if not _m[_b]:
            KEEP[_c, _BINS[_b]] = 0.0
_INDEX = {tuple(m): i for i, m in enumerate(MASKS)}
# Pairs (coalition with i, coalition without i, weight) for every player i.
_PAIRS = []
for _i in range(N):
    for _c, _m in enumerate(MASKS):
        if _m[_i]:
            continue
        _w = factorial(int(_m.sum())) * factorial(N - int(_m.sum()) - 1) / factorial(N)
        _with = _m.copy(); _with[_i] = True
        _PAIRS.append((_i, _INDEX[tuple(_with)], _c, _w))


def shapley(values):
    """values: (64, C) outputs per coalition -> (6, C) exact Shapley values."""
    phi = np.zeros((N, values.shape[1]))
    for i, with_i, without, w in _PAIRS:
        phi[i] += w * (values[with_i] - values[without])
    return phi


def explain(model, raw, valid, mean, std):
    """raw: (T, 3000) microvolts of the causal context, valid: (T,) bool -> (phi (6,5), p_full, p_empty)."""
    raw = np.asarray(raw, dtype=np.float64)
    spec = np.fft.rfft(raw, axis=1)
    variants = np.fft.irfft(spec[None] * KEEP[:, None, :], n=3000, axis=2)
    x = ((variants - mean) / std).astype(np.float32)
    x[:, ~np.asarray(valid, bool)] = 0.0
    mask = torch.from_numpy(np.repeat(np.asarray(valid, bool)[None], len(MASKS), 0))
    with torch.inference_mode():
        prob = torch.softmax(model(torch.from_numpy(x)[:, :, None, :], mask), 1).numpy()
    phi = shapley(prob)
    assert np.allclose(phi.sum(0), prob[-1] - prob[0], atol=1e-5)
    return phi, prob[-1], prob[0]
