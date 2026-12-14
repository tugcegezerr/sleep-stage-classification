"""Summarize the paired pilot after running --compare."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"experiments/cnn_lstm_stage06_7a/smoke"


def summarize():
    rows = []
    for arm in ("ce","weighted"):
        path = sorted(OUT.glob(arm+"_*.json"))[-1]
        r = json.loads(path.read_text())
        for seed in r["results"]:
            rows.append(dict(arm=arm,seed=seed["seed"],input=path.name,
                             pilot_seconds=r["seconds"],peak_gib=r["peak"]/2**30,
                             step_ms=1000*seed["step"],validation_s=seed["seconds"],
                             loss=seed["probe"]["loss"],manual=seed["probe"]["manual"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"summary.csv",index=False)
    print(df.to_string(index=False))
    for n in (3,5):
        seconds = n*4166*df.step_ms.sum()/1000+(n+3)*df.validation_s.sum()
        print(n,seconds/3600,"hours")
    ax = df.pivot(index="seed",columns="arm",values="step_ms").rename(
        columns={"ce":"CE","weighted":"Weighted CE"}).plot.bar(
        color=["#26547c","#109584"],rot=0,figsize=(7,4))
    ax.set(title="06.7-A  |  CPU pilot",ylabel="ms / training step",xlabel="Seed")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT/"steps.png",dpi=160)


if __name__=="__main__":
    summarize()
