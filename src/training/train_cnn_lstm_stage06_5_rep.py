"""Stage 06.5: single Fpz–Cz against Fpz–Cz + Pz–Oz.

The single-channel control is the Stage 06.4 arm with the higher three-seed mean of
best validation Macro-F1 (C10 on a tie). Its runs are reused as they are. The dual
arm D2 trains the same E06 protocol (scratch start, same seeds, epoch orders, LR
schedule, 10-epoch cap, patience 3, Macro-F1 checkpoint selection) with both EEG
channels, each standardised with its own training-set mean and std. Targets do not
depend on the channel choice, so both arms score the same 65,082 validation epochs.

`wait` blocks until all Stage 06.4 runs have finished, records the control choice and
then trains the three D2 seeds in parallel processes.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from train_cnn_lstm_stage06_1 import read
from train_cnn_lstm_stage06_4_rep import main as run, run_paths
from train_pilot_cnn import ROOT, save_json

CONFIG = ROOT / "configs/cnn_lstm_stage06_5_rep.json"


def control_runs(cfg):
    stage = read(ROOT / cfg["control_stage"])
    runs = {}
    for arm in cfg["control_arms"]:
        for seed in cfg["seeds"]:
            path = run_paths(arm, seed, stage)[1] / "evaluation.json"
            runs[(arm, seed)] = read(path) if path.is_file() else None
    return stage, runs


def select_control(cfg):
    stage, runs = control_runs(cfg)
    if any(report is None for report in runs.values()):
        return None
    means = {arm: float(np.mean([runs[(arm, seed)]["selection"]["best"] for seed in cfg["seeds"]]))
             for arm in cfg["control_arms"]}
    winner = max(cfg["control_arms"], key=lambda arm: (means[arm], arm == cfg["control_arms"][0]))
    return {"stage": cfg["control_stage"], "means": means, "winner": winner,
            "scheduler": stage["arms"][winner]["scheduler"],
            "runs": {f"{arm}_s{seed}": {"best": runs[(arm, seed)]["selection"]["best"],
                                        "best_step": runs[(arm, seed)]["selection"]["best_step"],
                                        "epochs": runs[(arm, seed)]["epochs"]}
                     for arm, seed in runs}}


def build_config(cfg, selection):
    built = dict(cfg)
    built["control"] = {"stage": selection["stage"], "winner": selection["winner"], "means": selection["means"]}
    built["arms"] = {cfg["dual_arm"]: {"mode": "full", "policy": "scratch", "scheduler": selection["scheduler"],
                                       "channels": cfg["channels"]}}
    return built


def selection_path(cfg):
    return ROOT / cfg["output"] / "control_selection.json"


def load_or_select(cfg):
    path = selection_path(cfg)
    if path.is_file():
        return read(path)
    selection = select_control(cfg)
    if selection is None:
        raise RuntimeError("Aşama 06.4 koşuları henüz tamamlanmadı.")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, selection)
    return selection


def wait_and_launch(cfg, poll_seconds=60):
    while select_control(cfg) is None:
        print(time.strftime("%H:%M:%S"), "06.4 bekleniyor...", flush=True)
        time.sleep(poll_seconds)
    selection = load_or_select(cfg)
    print(f"06.4 kontrol kolu: {selection['winner']} (ortalama Macro-F1 {selection['means']})", flush=True)
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    processes = []
    for seed in cfg["seeds"]:
        log = (logs / f"stage06_5_rep_s{seed}.log").open("a", encoding="utf-8")
        processes.append((seed, log, subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__)), cfg["dual_arm"], "--seed", str(seed)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)))
        print(f"{cfg['dual_arm']} seed {seed} başlatıldı (pid {processes[-1][2].pid})", flush=True)
    failed = []
    for seed, log, process in processes:
        code = process.wait()
        log.close()
        print(f"{cfg['dual_arm']} seed {seed} bitti, çıkış kodu {code}", flush=True)
        if code:
            failed.append(seed)
    if failed:
        raise SystemExit(f"Başarısız seed'ler: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("D2", "wait", "select"))
    parser.add_argument("--seed", type=int, choices=(20261210, 20261211, 20261212))
    args = parser.parse_args()
    config = read(CONFIG)
    if args.arm == "wait":
        wait_and_launch(config)
    elif args.arm == "select":
        print(load_or_select(config))
    else:
        if args.seed is None:
            parser.error("--seed is required")
        run(args.arm, args.seed, build_config(config, load_or_select(config)))
