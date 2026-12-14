"""Serial Stage 06.7-B queue. Stop immediately on training or audit failure."""
from pathlib import Path
import subprocess
import sys
import json
from time import perf_counter

root = Path(__file__).resolve().parents[1]
out = root/"experiments/cnn_lstm_stage06_7b"
for seed in ("20261210","20261211","20261212"):
    for arm in ("ce","focal"):
        folder = out/f"E06_{arm}_s{seed}"
        if (folder/"audit.json").exists():
            continue
        args = ["--seed",seed,"--arm",arm]
        if not (folder/"evaluation.json").exists():
            start = perf_counter()
            subprocess.run([sys.executable,"src/training/train_cnn_lstm_stage06_7b.py","--run",*args],
                           cwd=root,check=True,stdout=subprocess.DEVNULL)
            with (folder/"process.json").open("x") as handle:
                json.dump(dict(process_seconds=perf_counter()-start),handle)
        subprocess.run([sys.executable,"src/evaluation/verify_cnn_lstm_stage06_7b.py",*args],
                       cwd=root,check=True)
