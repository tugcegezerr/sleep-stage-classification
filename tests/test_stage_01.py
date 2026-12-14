"""Aşama 01 için epoch sınırları ve gerçek dosya bütünlüğü doğrulamaları."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/data_processing"))
from dataset_inventory import META, RAW, REPORT, digest, epoch_grid
from validate_dataset import inspect_pair


class EpochTests(unittest.TestCase):
    def test_gap_mixed_and_recording_boundary(self):
        labels, mixed, partial = epoch_grid(121, [
            (0, 30, "W"), (30, 15, "N1"), (45, 15, "N2"),
            (90, 30, "REM"), (121, 120, "?")
        ])
        self.assertEqual(labels.tolist(), ["W", "<eksik/örtüşen>", "<eksik/örtüşen>", "REM"])
        self.assertEqual((mixed, partial), (1, 1))

    def test_overlap_invalidates_an_otherwise_fully_covered_epoch(self):
        labels, mixed, _ = epoch_grid(30, [(0, 30, "W"), (10, 10, "N2")])
        self.assertEqual((labels.tolist(), mixed), (["<eksik/örtüşen>"], 1))


class LocalDatasetTests(unittest.TestCase):
    def test_checksum_of_every_download(self):
        manifest = json.loads((META / "manifest.json").read_text())
        self.assertEqual(len(manifest), 39)
        expected = {row[role] for row in manifest for role in ("psg", "hypnogram")}
        actual = {path.name for path in RAW.glob("*.edf")}
        expanded_path = META / "manifest_full_cassette.json"
        if expanded_path.is_file():
            expanded = json.loads(expanded_path.read_text(encoding="utf-8"))
            full_names = {row[role] for row in expanded for role in ("psg", "hypnogram")}
            self.assertLessEqual(expected, actual)
            self.assertLessEqual(actual, full_names)
        else:
            self.assertEqual(actual, expected)
        for row in manifest:
            for role in ("psg", "hypnogram"):
                with self.subTest(file=row[role]):
                    self.assertEqual(digest(RAW / row[role]), row[f"{role}_sha256"])

    def test_pilot_alignment_and_edf_plus_tail(self):
        info, annotations = inspect_pair(RAW / "SC4001E0-PSG.edf", RAW / "SC4001EC-Hypnogram.edf")
        self.assertEqual(info["offset_seconds"], 0)
        self.assertEqual(info["gap_seconds"], 0)
        self.assertEqual(info["overlap_seconds"], 0)
        self.assertEqual(info["duration_seconds"], 79500)
        self.assertEqual(annotations[-1], (79500, 6900, "Sleep stage ?"))

    def test_analysis_counts(self):
        summary = json.loads((REPORT / "dataset_summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["subjects"], summary["recordings"], summary["sha256_ok"]), (20, 39, 78))
        for scenario in ("Orijinal", "Beş sınıf", "Beş sınıf + 30 dk"):
            entries = [row for row in summary["classes"] if row["scenario"] == scenario]
            self.assertAlmostEqual(sum(row["percent"] for row in entries), 100)
            count = sum(row["epochs"] for row in entries)
            expected = {"Orijinal": summary["epochs"], "Beş sınıf": summary["usable_epochs"],
                        "Beş sınıf + 30 dk": summary["usable_epochs"] - summary["wake_removed"]}
            self.assertEqual(count, expected[scenario])


if __name__ == "__main__":
    unittest.main()
