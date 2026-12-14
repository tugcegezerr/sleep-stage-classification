"""Load the published Stage 05 E02 model and verify CPU inference."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/training"))
from pilot_cnn import PilotCNN


def main():
    path = ROOT / "models/stage05_E02_best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PilotCNN()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3000, 1))
    if logits.shape != (1, 5) or not torch.isfinite(logits).all():
        raise RuntimeError("Beklenen biçimde sonlu model çıktısı alınamadı.")
    print(f"{path.name}: CPU çıkarımı doğrulandı (1 epoch, 5 sınıf).")


if __name__ == "__main__":
    main()
