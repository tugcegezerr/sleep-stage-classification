"""Run only the missing matched seeds of the Stage 06.2 protocol."""
import argparse
from copy import deepcopy

import numpy as np
import torch

from train_cnn_lstm_pilot import sha256
from train_cnn_lstm_stage06_2 import CONFIG, read, main as run
from train_cnn_lstm_stage06_1 import create_model, state_fingerprint
from train_pilot_cnn import ROOT

OUT = ROOT / "experiments/cnn_lstm_stage06_3"
STAGE63 = ROOT / "configs/cnn_lstm_stage06_3.json"


def make_config(parent, arm, seed):
    cfg = deepcopy(parent)
    cfg["seed"] = seed
    if arm == "E04-B":
        cfg["arms"][arm] = {
            "mode": "frozen", "policy": "restart",
            "source": f"models/stage06_1_E04-B_s{seed}.pt",
            "source_evaluation": f"experiments/cnn_lstm_stage06_1/E04-B_s{seed}/evaluation.json",
        }
    else:
        cfg["arms"][arm] = {"mode": "full", "policy": "scratch"}
    return cfg


def validate_reuse(parent):
    base = read(ROOT / parent["base_config"])
    stage62 = ROOT / "experiments/cnn_lstm_stage06_2"
    previous = ROOT / "experiments/cnn_lstm_stage06_1"
    metadata_hash = sha256(ROOT / "data/processed/epochs.csv")
    cnn = torch.load(ROOT / base["cnn_checkpoint"], weights_only=True, map_location="cpu")["model_state"]
    result = {}
    for arm in ("E04-B", "E06"):
        arm_cfg = parent["arms"][arm]
        directory = stage62 / arm
        report = read(directory / "evaluation.json")
        assert report["provenance"]["config"] == parent and report["provenance"]["base"] == base
        assert report["provenance"]["metadata_sha256"] == metadata_hash
        assert report["provenance"]["source_sha256"] == sha256(ROOT / arm_cfg["source"])
        assert report["checkpoint_reload_verified"] and report["seen_unique"] == 133309
        assert report["steps_per_epoch"] == 4166 and report["global_step"] <= 5 * 4166
        selected = max(report["history"], key=lambda check: check["macro_f1"])
        assert selected["step"] == report["selection"]["best_step"] and len(selected["participants"]) == 12
        weights = torch.load(ROOT / f"models/stage06_2_{arm}_best.pt", weights_only=True, map_location="cpu")
        assert weights["step"] == selected["step"] and weights["scores"]["confusion"] == selected["confusion"]
        pred = np.load(directory / f"predictions_{selected['step']}.npy", allow_pickle=False)
        assert pred.shape == (65082,)
        if arm == "E04-B":
            assert arm_cfg["policy"] == "restart" and report["initial_step"] == 0
            assert all(torch.equal(value, cnn[key.replace("encoder.", "features.", 1)])
                       for key, value in weights["state"].items() if key.startswith("encoder."))
        else:
            pilot = read(previous / "E06/evaluation.json")
            source = torch.load(ROOT / arm_cfg["source"], weights_only=True, map_location="cpu")
            # Phase 06.1 E06 began with exactly the same random model and ran the
            # first 400 updates of epoch zero, whose optimizer/RNG were restored.
            initial = create_model(base, parent["seed"]).configure_encoder("full")
            assert pilot["initial_state_sha256"] == state_fingerprint(initial) and pilot["cnn_sha256"] is None
            assert source["steps"] == report["initial_step"] == 400
            assert all(int(state["step"]) == 400 for state in source["optimizer"]["state"].values())
            assert report["history"][0]["confusion"] == pilot["final"]["confusion"]
            assert "optimizer" in source and "rng_state" in source
        result[arm] = report
    assert result["E04-B"]["provenance"]["validation_sha256"] == result["E06"]["provenance"]["validation_sha256"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("E04-B", "E06", "verify"))
    parser.add_argument("--seed", type=int, choices=(20261211, 20261212))
    args = parser.parse_args()
    plan = read(STAGE63)
    parent = read(ROOT / plan["parent"])
    assert ROOT / plan["parent"] == CONFIG
    if args.arm == "verify":
        validate_reuse(parent)
        print("Seed 20261210: both existing runs conform; no retraining.")
        return
    if args.seed is None:
        parser.error("--seed is required for a new run")
    cfg = make_config(parent, args.arm, args.seed)
    if args.arm == "E04-B":
        spec = cfg["arms"][args.arm]
        source = read(ROOT / spec["source_evaluation"])
        base = read(ROOT / cfg["base_config"])
        assert source["seed"] == args.seed and source["steps"] == 2000 and source["context"] == 5
        assert source["cnn_sha256"] == sha256(ROOT / base["cnn_checkpoint"])
        assert source["checkpoint_sha256"] == sha256(ROOT / spec["source"])
    run(args.arm, cfg, OUT, "stage06_3", f"{args.arm}_s{args.seed}")


if __name__ == "__main__":
    main()
