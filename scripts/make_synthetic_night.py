"""Synthetic one-night Sleep-EDF pair (PSG + hypnogram) for trying the live demo.

The EEG is generated from scratch, epoch by epoch, from textbook stage features
(no recorded samples are copied):
  W    alpha 8-12 Hz, muscle activity (20-45 Hz), eye blinks
  N1   theta 4-7 Hz, weak alpha, slow rolling eye movements, vertex waves
  N2   theta background, sleep spindles 12-14 Hz, K-complexes
  N3   high-amplitude delta 0.5-2 Hz
  REM  low-amplitude theta, saw-tooth waves, rapid eye movements
A 1/f background is added to every epoch. The hypnogram is a typical night:
~30 min awake, five 90-minute cycles (N3 early, REM growing later), short awakenings.

Files follow the Sleep-EDF layout the demo reads: EEG Fpz-Cz, 100 Hz, 30 s records,
physical +-192 uV on 12 bits, and an EDF+C annotation file with "Sleep stage ..." labels.

Usage:  python scripts/make_synthetic_night.py [--seed 7] [--out data/synthetic]
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

FS, EPOCH = 100, 30
N = FS * EPOCH
LABEL = {"W": "Sleep stage W", "N1": "Sleep stage 1", "N2": "Sleep stage 2", "N3": "Sleep stage 3",
         "REM": "Sleep stage R"}
P_MIN, P_MAX, D_MIN, D_MAX = -192.0, 192.0, -2048, 2047


# ------------------------------------------------------------------ hypnogram
def hypnogram(rng):
    """Epoch-level stage list for one night (sleep onset after ~30 min, five cycles)."""
    def block(stage, minutes):
        return [stage] * max(1, int(round(minutes * 2 * rng.uniform(0.8, 1.2))))

    night = block("W", 30) + block("N1", 6)
    n3 = [35, 25, 10, 3, 0]
    rem = [8, 15, 22, 28, 30]
    for c in range(5):
        night += block("N2", 18 if c else 12)
        if n3[c]:
            night += block("N3", n3[c]) + block("N2", 8)
        if c and rng.random() < 0.6:  # brief awakening between cycles
            night += block("W", 2) + block("N1", 3) + block("N2", 6)
        night += block("REM", rem[c])
    night += block("N1", 3) + block("W", 30)
    # sprinkle realistic one-epoch transitions
    for i in range(1, len(night) - 1):
        if night[i] == "N2" and rng.random() < 0.03:
            night[i] = "N1"
        elif night[i] == "REM" and rng.random() < 0.02:
            night[i] = "W"
    return night


# ------------------------------------------------------------------ signal parts
t = np.arange(N) / FS


def pink(rng, std, alpha=1.0):
    spec = np.fft.rfft(rng.normal(size=N))
    f = np.fft.rfftfreq(N, 1 / FS)
    spec[1:] /= f[1:] ** (alpha / 2)
    spec[0] = 0
    x = np.fft.irfft(spec, n=N)
    return x / x.std() * std


def band(rng, lo, hi, std):
    spec = np.fft.rfft(rng.normal(size=N))
    f = np.fft.rfftfreq(N, 1 / FS)
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n=N)
    return x / (x.std() + 1e-12) * std


def envelope(rng, rate=0.3):
    """Slow waxing/waning amplitude in [0.3, 1]."""
    e = band(rng, 0.05, rate, 1.0)
    return 0.3 + 0.7 * (e - e.min()) / (np.ptp(e) + 1e-12)


def bursts(rng, count, make):
    x = np.zeros(N)
    for _ in range(count):
        wave = make()
        start = rng.integers(0, N - len(wave))
        x[start:start + len(wave)] += wave
    return x


def spindle(rng):
    def make():
        n = int(rng.uniform(0.6, 1.5) * FS)
        tt = np.arange(n) / FS
        return np.sin(2 * np.pi * rng.uniform(12, 14) * tt) * np.hanning(n) * rng.uniform(15, 25)
    return make


def k_complex(rng):
    def make():
        n = int(rng.uniform(0.6, 1.0) * FS)
        tt = np.linspace(0, 1, n)
        return (-rng.uniform(60, 90) * np.exp(-((tt - 0.3) / 0.12) ** 2)
                + rng.uniform(30, 50) * np.exp(-((tt - 0.65) / 0.18) ** 2))
    return make


def blink(rng, amp=(60, 120), width=(0.15, 0.3)):
    def make():
        n = int(1.0 * FS)
        tt = np.linspace(-0.5, 0.5, n)
        return rng.uniform(*amp) * np.exp(-(tt / rng.uniform(*width) * 2) ** 2)
    return make


def rem_saccade(rng):
    def make():
        n = int(rng.uniform(0.3, 0.6) * FS)
        sign = rng.choice([-1, 1])
        return sign * rng.uniform(40, 90) * np.tanh(np.linspace(-3, 3, n)) * np.hanning(n)
    return make


def sawtooth_burst(rng):
    def make():
        n = int(rng.uniform(1.0, 2.5) * FS)
        f = rng.uniform(2, 3)
        tt = np.arange(n) / FS
        return ((tt * f) % 1 - 0.5) * 2 * rng.uniform(15, 25) * np.hanning(n)
    return make


def epoch(stage, rng):
    if stage == "W":
        x = pink(rng, 7) + band(rng, 8, 12, 9) * envelope(rng) + band(rng, 20, 45, 5)
        x += bursts(rng, rng.integers(0, 4), blink(rng))
    elif stage == "N1":
        x = pink(rng, 7) + band(rng, 4, 7, 9) + band(rng, 8, 12, 3) + band(rng, 0.2, 0.6, 12)
        x += bursts(rng, rng.integers(0, 2), blink(rng, (40, 70), (0.3, 0.5)))
    elif stage == "N2":
        x = pink(rng, 9) + band(rng, 4, 7, 8) + band(rng, 0.5, 2, 10)
        x += bursts(rng, rng.integers(1, 4), spindle(rng))
        x += bursts(rng, rng.integers(0, 3), k_complex(rng))
    elif stage == "N3":
        x = pink(rng, 8) + band(rng, 0.5, 2, rng.uniform(35, 50)) + band(rng, 4, 7, 4)
        x += bursts(rng, rng.integers(0, 2), spindle(rng)) * 0.5
    else:  # REM
        x = pink(rng, 6) + band(rng, 4, 7, 8) + band(rng, 20, 45, 1.5)
        x += bursts(rng, rng.integers(0, 3), sawtooth_burst(rng))
        x += bursts(rng, rng.integers(1, 6), rem_saccade(rng))
    return x


# ------------------------------------------------------------------ EDF writing
def field(value, width):
    s = str(value)
    if len(s) > width:
        raise ValueError(f"EDF field too long: {s!r}")
    return s.ljust(width).encode("ascii")


def edf_header(start, records, seconds, signals, reserved=""):
    ns = len(signals)
    head = (field(0, 8) + field("X X X Synthetic_night", 80)
            + field(f"Startdate {start:%d-%b-%Y}".upper().replace("STARTDATE", "Startdate") + " X X X", 80)
            + field(f"{start:%d.%m.%y}", 8) + field(f"{start:%H.%M.%S}", 8)
            + field(256 * (ns + 1), 8) + field(reserved, 44) + field(records, 8) + field(seconds, 8) + field(ns, 4))
    for key, width in (("label", 16), ("transducer", 80), ("unit", 8), ("pmin", 8), ("pmax", 8),
                       ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("samples", 8)):
        head += b"".join(field(s[key], width) for s in signals)
    head += b"".join(field("", 32) for _ in signals)
    return head


def write_psg(path, start, signal_uv):
    records = len(signal_uv) // N
    scale = (D_MAX - D_MIN) / (P_MAX - P_MIN)
    digital = np.clip(np.round((signal_uv - P_MIN) * scale + D_MIN), D_MIN, D_MAX).astype("<i2")
    sig = dict(label="EEG Fpz-Cz", transducer="Synthetic EEG", unit="uV", pmin=int(P_MIN), pmax=int(P_MAX),
               dmin=D_MIN, dmax=D_MAX, prefilter="Synthetic (no filtering)", samples=N)
    with path.open("wb") as f:
        f.write(edf_header(start, records, EPOCH, [sig]))
        f.write(digital.tobytes())


def write_hypnogram(path, start, stages):
    tal = b"+0\x14\x14\x00"
    i = 0
    while i < len(stages):
        j = i
        while j < len(stages) and stages[j] == stages[i]:
            j += 1
        tal += f"+{i * EPOCH}\x15{(j - i) * EPOCH}\x14{LABEL[stages[i]]}\x14\x00".encode("ascii")
        i = j
    if len(tal) % 2:
        tal += b"\x00"
    sig = dict(label="EDF Annotations", transducer="", unit="", pmin=0, pmax=1, dmin=-32768, dmax=32767,
               prefilter="", samples=len(tal) // 2)
    with path.open("wb") as f:
        f.write(edf_header(start, 1, 0, [sig], reserved="EDF+C"))
        f.write(tal)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "synthetic")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    stages = hypnogram(rng)
    signal = np.concatenate([epoch(s, rng) for s in stages])
    a.out.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 12, 13, 22, 30, 0)
    psg = a.out / f"SY{a.seed:04d}E0-PSG.edf"
    hyp = a.out / f"SY{a.seed:04d}EH-Hypnogram.edf"
    write_psg(psg, start, signal)
    write_hypnogram(hyp, start, stages)
    counts = {k: stages.count(k) for k in LABEL}
    clipped = float(np.mean(np.abs(signal) >= P_MAX))
    print(f"{psg.name}, {hyp.name}: {len(stages)} epochs ({len(stages) / 120:.1f} h), {counts}, "
          f"clipped {clipped:.4%}")


if __name__ == "__main__":
    main()
