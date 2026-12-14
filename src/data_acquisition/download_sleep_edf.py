"""PhysioNet'in 2013 SC kayıt listesindeki ilk 20 kişiyi indir."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/dataset_config.json").read_text())
BASE = CONFIG["base_url"]
RAW = ROOT / CONFIG["raw_dir"]
META = ROOT / "data/interim"
sys.path.insert(0, str(ROOT / "src/data_processing"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(relative, target, checksum=None):
    url = BASE + relative
    if target.exists():
        if checksum and sha256(target) != checksum:
            raise ValueError(f"Mevcut dosyanın SHA-256 değeri farklı: {target}")
        logging.info("Önbellek %s %s", url, checksum or "")
        return
    temporary = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, 5):
        try:
            with urlopen(url, timeout=75) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, 1024 * 1024)
                size = response.headers.get("Content-Length")
            if size is not None and temporary.stat().st_size != int(size):
                raise ValueError("HTTP içerik uzunluğu uyuşmuyor")
            if checksum and sha256(temporary) != checksum:
                raise ValueError("SHA-256 uyuşmuyor")
            temporary.rename(target)
            logging.info("İndirildi %s %s bayt SHA256=%s", url, target.stat().st_size,
                         checksum or "resmî özet yok")
            return
        except (OSError, ValueError) as error:
            temporary.unlink(missing_ok=True)
            logging.warning("Deneme %s %s %s", attempt, url, error)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main():
    from validate_dataset import inspect_pair

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--full-cassette", action="store_true")
    args = parser.parse_args()
    if args.full_cassette and args.pilot:
        parser.error("Kapsam seçeneklerini ayrı kullanın.")
    record_list = "RECORDS" if args.full_cassette else "RECORDS-v1"
    log_name = "download_full_cassette.log" if args.full_cassette else "download.log"
    for directory in (RAW, META, ROOT / "logs"):
        directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs" / log_name, encoding="utf-8"),
                                  logging.StreamHandler()])
    for path in ("SHA256SUMS.txt",):
        fetch(path, META / path)
    checksums = dict(line.strip().split(maxsplit=1)[::-1]
                     for line in (META / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    fetch(record_list, META / record_list, checksums.get(record_list))
    names = [Path(name).name for name in (META / record_list).read_text().splitlines()
             if Path(name).name.startswith("SC")]
    people = sorted({name[:5] for name in names})
    if not args.full_cassette:
        people = people[:CONFIG["subjects"]]
    pairs = []
    for psg in sorted(names):
        if psg[:5] not in people:
            continue
        matches = [name for name in checksums if re.fullmatch(
            f"sleep-cassette/{psg[:6]}[A-Z0-9]{{2}}-Hypnogram[.]edf", name)]
        if len(matches) != 1:
            raise ValueError(f"Hipnogram eşleşme sayısı {len(matches)}: {psg}")
        pairs.append((f"sleep-cassette/{psg}", matches[0]))

    def acquire(relative):
        fetch(relative, RAW / Path(relative).name, checksums[relative])

    def acquire_pair(pair):
        for entry in pair:
            acquire(entry)

    if args.full_cassette:
        entries = {name for pair in pairs for name in pair}
        official = {name for name in checksums if name.startswith("sleep-cassette/") and name.endswith(".edf")}
        if (len(people), len(pairs), len(entries)) != (78, 153, 306) or entries != official:
            raise ValueError("SC kapsamı resmî liste ve SHA-256 diziniyle uyuşmuyor.")
        free = shutil.disk_usage(RAW).free
        logging.info("İndirme öncesi boş alan: %s bayt", free)
        if free < 9_000_000_000:
            raise OSError("PhysioNet koleksiyon boyutu ve analiz çıktıları için yetersiz boş alan.")
    pilot = pairs[0]
    acquire_pair(pilot)
    info, annotations = inspect_pair(*(RAW / Path(name).name for name in pilot))
    excess = [(start, label) for start, duration, label in annotations
              if start < 0 or start + duration > info["duration_seconds"]]
    unscored_tail = all(start >= info["duration_seconds"] and label == "Sleep stage ?"
                        for start, label in excess)
    if (not annotations or info["offset_seconds"] or info["gap_seconds"]
            or info["overlap_seconds"] or not unscored_tail):
        raise ValueError(f"Pilot zaman doğrulamasından geçemedi: {info}")
    logging.info("Pilot doğrulandı: %s, %s anotasyon; kayıt dışı puanlanmamış kuyruk %s sn", pilot, len(annotations), info["outside_seconds"])
    if args.pilot:
        return
    fetch("SC-subjects.xls", META / "SC-subjects.xls", checksums["SC-subjects.xls"])
    manifest = [{"psg": Path(p).name, "hypnogram": Path(h).name,
                 "psg_sha256": checksums[p], "hypnogram_sha256": checksums[h],
                 "psg_url": BASE + p, "hypnogram_url": BASE + h} for p, h in pairs]
    manifest_path = META / ("manifest_full_cassette.json" if args.full_cassette else "manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=10 if args.full_cassette else CONFIG["parallel_downloads"]) as pool:
        list(pool.map(acquire_pair, pairs[1:]))


if __name__ == "__main__":
    main()
