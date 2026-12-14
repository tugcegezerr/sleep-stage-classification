"""Verify published Stage 06.3 artifacts and run CPU smoke inference."""
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/training"))
from cnn_lstm import SleepCNNLSTM
from pilot_cnn import PilotCNN


def main():
    selection = json.loads((ROOT / "configs/cnn_lstm_stage06_3_selection.json").read_text(encoding="utf-8"))
    for name, expected in selection["sha256"].items():
        path = ROOT / name
        data = path.read_bytes()
        if path.suffix in (".json", ".csv", ".md", ".ipynb"):
            data = data.replace(b"\r\n", b"\n")
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 uyuşmuyor: {name}")
    torch.set_num_threads(2)
    x = torch.zeros(1, 5, 1, 3000)
    mask = torch.tensor([[False, False, True, True, True]])
    for run in selection["runs"]:
        evaluation = json.loads((ROOT / run["evaluation"]).read_text(encoding="utf-8"))
        for label in ("best", "last"):
            checkpoint = torch.load(ROOT / run[label], weights_only=True, map_location="cpu")
            step = evaluation["selection"]["best_step"] if label == "best" else evaluation["global_step"]
            metrics = next(row for row in evaluation["history"] if row["step"] == step)
            if checkpoint["step"] != step or checkpoint["scores"]["confusion"] != metrics["confusion"]:
                raise ValueError(f"Değerlendirme kaydı uyuşmuyor: {run[label]}")
            config = checkpoint["provenance"]["base"]
            model = SleepCNNLSTM(PilotCNN(), config["hidden_size"], config["dropout"]).eval()
            model.load_state_dict(checkpoint["state"], strict=True)
            with torch.inference_mode():
                logits = model(x, mask)
            if logits.shape != (1, 5) or not torch.isfinite(logits).all():
                raise ValueError(f"Geçersiz model çıktısı: {run[label]}")
        print(f"{run['arm']} seed {run['seed']}: en iyi ve son ağırlık doğrulandı.")
    print(f"{len(selection['sha256'])} dosyanın SHA-256 özeti eşleşti.")


if __name__ == "__main__":
    main()
