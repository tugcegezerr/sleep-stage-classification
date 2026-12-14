"""Sleep Cassette genişlemesinin karşılaştırma CSV ve raporunu üret."""
import json

import pandas as pd

from dataset_inventory import META, RAW, REPORT, ROOT, digest
from methodology_analysis import scan_rails

FULL = REPORT / "full_sleep_cassette"


def csv(directory, name):
    return pd.read_csv(directory / f"{name}.csv")


def class_counts(summary, scenario):
    return {row["label"]: row["epochs"] for row in summary["classes"]
            if row["scenario"] == scenario}


def metrics(directory):
    summary = json.loads((directory / "dataset_summary.json").read_text(encoding="utf-8"))
    subjects = csv(directory, "subject_statistics")
    rec = csv(directory, "recording_statistics")
    chan = csv(directory, "channel_statistics")
    ann = csv(directory, "annotation_inventory")
    files = csv(directory, "dataset_inventory")
    n1 = subjects["Beş sınıf / N1"].fillna(0)
    temperature = chan[chan.channel == "Temp rectal"]
    annotation_age = subjects.age.dropna()
    positive = ann[ann.duration_seconds > 0].merge(rec[["recording", "seconds"]], on="recording")
    beyond = (positive.onset_seconds + positive.duration_seconds -
              positive[["seconds", "onset_seconds"]].max(axis=1)).clip(lower=0)
    before = (positive[["duration_seconds"]].duration_seconds.clip(upper=-positive.onset_seconds)
              .clip(lower=0))
    support = {name: int((subjects[f"Beş sınıf / {name}"].fillna(0) > 0).sum())
               for name in ("W", "N1", "N2", "N3", "REM")}
    quality = {
        "rail_record_channels": int((chan.rail_samples.fillna(0) > 0).sum()),
        "rail_samples": int(chan.rail_samples.fillna(0).sum()),
        "temperature_flags": int(((temperature["min"] < 30) | (temperature["max"] > 45)).sum()),
        "temperature_recordings": len(temperature),
        "outside_recordings": int((rec.outside_seconds > 0).sum()),
        "outside_seconds": float(rec.outside_seconds.sum()),
        "outside_scored_seconds": float(((beyond + before)[positive.label.isin(
            ["Sleep stage W", "Sleep stage 1", "Sleep stage 2", "Sleep stage 3",
             "Sleep stage 4", "Sleep stage R"])]).sum()),
        "offset_recordings": int((rec.offset_seconds != 0).sum()),
        "gap_seconds": float(rec.gap_seconds.sum()),
        "overlap_seconds": float(rec.overlap_seconds.sum()),
        "partial_seconds": int(rec.partial_seconds.sum()),
        "stage_grid_anomalies": int(rec.stage_grid_anomalies.sum()),
        "unknown_annotation_runs": int((~ann.known).sum()),
    }
    result = {key: summary[key] for key in ("subjects", "recordings", "files", "total_bytes",
              "hours", "epochs", "usable_epochs", "wake_removed", "mixed_epochs",
              "invalid_samples", "invalid_signal_epochs", "constant_channels")}
    result.update(quality)
    result.update(age_min=int(annotation_age.min()), age_median=float(annotation_age.median()),
                  age_max=int(annotation_age.max()), age_known=int(annotation_age.size),
                  sex_f1=int((subjects.sex_code_f1 == 1).sum()),
                  sex_code_2=int((subjects.sex_code_f1 == 2).sum()),
                  sex_unknown=int(subjects.sex_code_f1.isna().sum()),
                  n1_participants=support["N1"], n1_min=int(n1.min()), n1_max=int(n1.max()),
                  n1_median=float(n1.median()), invalid_epochs=summary["epochs"]-summary["usable_epochs"],
                  full_ratio=summary["imbalance"]["Beş sınıf"]["max_min_ratio"],
                  crop_ratio=summary["imbalance"]["Beş sınıf + 30 dk"]["max_min_ratio"],
                  one_eeg_float32_bytes=summary["usable_epochs"]*3000*4)
    for scenario in ("Orijinal", "Beş sınıf", "Beş sınıf + 30 dk"):
        result.update({f"{scenario} / {label}": count for label, count in class_counts(summary, scenario).items()})
    assert (len(files), len(rec), len(subjects)) == (summary["files"], summary["recordings"], summary["subjects"])
    assert files.sha256_ok.all() and int(files.bytes.sum()) == summary["total_bytes"]
    assert int(rec.epochs.sum()) == summary["epochs"]
    assert int(subjects.usable_epochs.sum()) == int(rec.usable_epochs.sum()) == summary["usable_epochs"]
    assert int(rec.wake_removed.sum()) == summary["wake_removed"]
    original, valid, cropped = [class_counts(summary, name) for name in
                                ("Orijinal", "Beş sınıf", "Beş sınıf + 30 dk")]
    assert sum(original.values()) == summary["epochs"]
    assert sum(valid.values()) == summary["usable_epochs"]
    assert sum(cropped.values()) == summary["usable_epochs"] - summary["wake_removed"]
    assert valid["W"] - cropped["W"] == summary["wake_removed"]
    return result, summary, files, chan, support


def main():
    old, _, previous, _, _ = metrics(REPORT)
    full, summary, files, chan, support = metrics(FULL)
    prior_names = set(previous.name)
    manifest = json.loads((META / "manifest_full_cassette.json").read_text(encoding="utf-8"))
    roles = {row[role]: row[f"{role}_sha256"] for row in manifest for role in ("psg", "hypnogram")}
    assert (full["subjects"], full["recordings"], full["files"]) == (78, 153, 306)
    assert {path.name for path in RAW.glob("*.edf")} == set(files.name) == set(roles)
    assert dict(zip(files.name, files.sha256)) == roles
    assert all(digest(RAW / name) == checksum for name, checksum in roles.items())
    assert len(prior_names) == 78 and set(previous.sha256) <= set(files.sha256)
    assert summary["reused_recordings"] == 39
    legacy_rails = csv(ROOT / "reports/methodology", "digital_rail_runs")
    new_psgs = files[(files.role == "psg") & ~files.name.isin(prior_names)]
    new_rails = pd.DataFrame(row for file in new_psgs.itertuples()
                            for row in scan_rails(RAW / file.name, file.recording))
    rails = pd.concat([legacy_rails, new_rails], ignore_index=True)
    matches = rails.groupby(["recording", "channel"]).hits.sum()
    assert matches.to_dict() == chan.set_index(["recording", "channel"]).rail_samples.to_dict()
    rails["side_hit_percent"] = 100 * rails.hits / rails.samples
    rails.to_csv(FULL / "digital_rail_runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"metric": key, "sc39": old.get(key, 0), "full_sc": full.get(key, 0)}
                  for key in dict.fromkeys([*old, *full])]).to_csv(
        FULL / "subset_comparison.csv", index=False, encoding="utf-8-sig")
    summary["quality"] = {k: full[k] for k in full if k in (
        "outside_recordings", "outside_seconds", "outside_scored_seconds", "offset_recordings",
        "gap_seconds", "overlap_seconds", "partial_seconds", "stage_grid_anomalies",
        "unknown_annotation_runs", "rail_record_channels", "rail_samples",
        "temperature_flags", "temperature_recordings")}
    summary["class_participant_support"] = support
    summary["invalid_epochs"] = full["invalid_epochs"]
    summary["new_files"] = 306 - len(prior_names)
    (FULL / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    classes = ("W", "N1", "N2", "N3", "REM")
    lines = []
    for scenario in ("Orijinal", "Beş sınıf", "Beş sınıf + 30 dk"):
        lines.append(f"### {scenario}\n")
        for row in summary["classes"]:
            if row["scenario"] == scenario:
                label = row["label"]
                prior = old.get(f"{scenario} / {label}", 0)
                lines.append(f"- {label} — SC39 {prior:,} → tam SC {row['epochs']:,} (%{row['percent']:.2f})")
        lines.append("")
    quality_lines = []
    for channel, part in rails.groupby("channel"):
        touched = part.groupby("recording").hits.sum()
        selected = part[part.recording.isin(new_psgs.recording)]
        quality_lines.append(
            f"- {channel}: {int((touched > 0).sum())} gece, {int(touched.sum()):,} örnek "
            f"(%{200 * part.hits.sum() / part.samples.sum():.5f}), "
            f"en uzun {part.longest_seconds.max():.2f} sn. Eklenen gecelerin temas sayısı {int(selected.hits.sum()):,}.")
    acquisition = chan.groupby(["channel", "hz"], dropna=False).size()
    acquisition_text = "\n".join(f"- {name} — {hz:g} Hz, {n} gece."
                                 for (name, hz), n in acquisition.items())
    raw_gb = full["total_bytes"] / 1e9
    one_gb = full["one_eeg_float32_bytes"] / 1e9
    ratio = full["usable_epochs"] / old["usable_epochs"]
    estimated_train = round(.65 * full["usable_epochs"])
    lower = 16 * 5 * estimated_train / 500 / 3600
    upper = 16 * 10 * estimated_train / 100 / 3600
    text = f"""# Aşama 02.1 · Sleep Cassette genişlemesi

## Kapsam ve doğrulama

Resmî RECORDS listesinden yalnız Sleep Cassette alındı. {summary['new_files']} yeni EDF, toplam {full['subjects']} kişi, {full['recordings']} gece ve {full['files']} EDF. Tüm eşler SHA-256 ile doğrulandı. Ham veri {full['total_bytes']:,} bayt ({raw_gb:.3f} GB), {full['hours']:.2f} saat. İndirme öncesi C: boş alanı yaklaşık 197,26 GB. Önceki 78 dosya önbellekten doğrulandı. Resmî kayıp geceler SC413 gece 2, SC436 gece 1 ve SC452 gece 1. [PhysioNet](https://www.physionet.org/content/sleep-edfx/1.0.0/) · [RECORDS](https://physionet.org/content/sleep-edfx/1.0.0/RECORDS) · [SHA-256](https://physionet.org/files/sleep-edfx/1.0.0/SHA256SUMS.txt)

SHA-256 eşleşen 39 SC39 gecesi için Aşama 01’in kayıt, anotasyon, kanal ve sınıf sonuçları kullanıldı. Yeni 114 gece mevcut epoch, kalibrasyon, geçerlilik ve kırpma kurallarıyla tarandı. Aşama 02 dijital temas serileri ilk 39 gece için kullanıldı. Yeni geceler aynı algoritmayla tarandı. Geniş kapsamın CSV, JSON ve grafikleri [EDA dizininde](eda/full_sleep_cassette/).

## Ölçülen farklar

- Yaş {old['age_min']}–{old['age_max']} (medyan {old['age_median']:g}) → {full['age_min']}–{full['age_max']} (medyan {full['age_median']:g}). Yaş kaydı {full['age_known']}/{full['subjects']}. Cinsiyet kaynak kodu 1/2, sırasıyla {full['sex_f1']}/{full['sex_code_2']} kişi. Kayıp kod {full['sex_unknown']}.
- {full['epochs']:,} tam bölüm, {full['usable_epochs']:,} geçerli ve {full['invalid_epochs']:,} eğitim/ölçüm dışı bölüm. N1 kapsamı {old['n1_participants']}/20 → {full['n1_participants']}/78, kişi başına N1 {full['n1_min']}–{full['n1_max']} (medyan {full['n1_median']:g}). Beş evrenin kişi desteği {', '.join(f'{label} {support[label]}/78' for label in classes)}.
- ±30 dk senaryosu {full['wake_removed']:,} Wake bölümü çıkarıyor. Toplam {full['usable_epochs'] - full['wake_removed']:,} geçerli bölüm kalıyor. Tam ve kırpılmış oran {full['full_ratio']:.2f}:1 → {full['crop_ratio']:.2f}:1. İlk 20 kişinin oranları {old['full_ratio']:.2f}:1 → {old['crop_ratio']:.2f}:1.
- Daha geniş yaş ve N1 kapsamı, kişi dışı genelleme değerlendirmesini güçlendirir. Evde tarihsel ölçüm, tek kaynak, etiket standardı ve cihaz özellikleri dış geçerliği sınırlar. Geçerli epoch hacmi {ratio:.2f} kat.

{chr(10).join(lines)}
## Kanal ve kalite

{acquisition_text}

{chr(10).join(quality_lines)}

Dijital sınır teması artefakt kanıtı olarak tek başına kullanılmaz. Rektal sıcaklık keşif eşiği 30–45 °C dışında {old['temperature_flags']}/{old['temperature_recordings']} → {full['temperature_flags']}/{full['temperature_recordings']} gece. Başlık sınırı dışı/sonlu olmayan örnek {full['invalid_samples']}, etkilenen epoch {full['invalid_signal_epochs']}, sabit kayıt-kanal {full['constant_channels']}. Etiket başlangıç farkı {full['offset_recordings']} gece, iç boşluk {full['gap_seconds']:g} sn, örtüşme {full['overlap_seconds']:g} sn. Birden fazla anotasyona dokunan epoch {full['mixed_epochs']}; kısmi son süre {full['partial_seconds']} sn; grid anomalisi {full['stage_grid_anomalies']}; bilinmeyen anotasyon {full['unknown_annotation_runs']}. PSG dışında {full['outside_recordings']} gece ve {full['outside_seconds']/3600:.2f} saat anotasyon, bunun {full['outside_scored_seconds']:g} saniyesi beş hedef evreden biri. Kayıt dışı zaman epoch paydasına girmez. Beş hedef evreden kayıt dışı kalan zamanın tamamı SC4362’nin PSG sonrasına uzanan 15.120 saniyelik Wake anotasyonudur.

## Onaya sunulan deney düzeni

SC39’daki kişiler yalnız pilot geliştirme ve geniş veri eğitim/doğrulama rollerine aday. Bağımsız nihai test, yalnız eklenen 58 kişi arasından önceden mühürlenecek ve eğitim, özellik öğrenme, model seçimi ile eşik ayarına girmeyecek. İki gecesi olan kişi tek grupta tutulur. Yaş, sınıf desteği ve gece yükü grup bazında denetlenir. Bu aşamada kişi kimliği ataması yapılmadı.

1. Pilot tek EEG 1D-CNN ile throughput, RAM, sınıf metriği ve zaman bütçesini ölç. Küçük, kişi ayrımlı pilot yalnız geliştirme amaçlıdır.
2. Geniş geliştirme kapsamında aynı kişi validasyonunda tam 1D-CNN, yalnız eğitimde ±30 dk kırpma ve yalnız eğitimde Class Weight karşılaştırılır. Wake korunur. Kırpma ve ağırlığı çapraz çoğaltma düşük öncelikli.
3. En fazla iki finalist için, aynı kanal/bütçe ile 1D-CNN ve kısa nedensel CNN–LSTM kıyasla. Birincil metrik makro F1, Wake/N1 F1 ve kişi varyasyonu ayrıca. Ortak test tam geçerli kapsam. Uzman etiketli kırpılmış kıyas ikincil ve isteğe bağlı.
4. Dört dış kat gerekirse yalnız geliştirme havuzunda iki sabit aday ile uygula. Mühürlü bağımsız test bir kez kullanılır. CPU bütçesi sınırlıysa sabit grup validasyonunda adayları daralt ve bağımsız testi tek sefer uygula. Onaydan önce hiçbir kat veya test kişisi seçilmedi.

## Kaynak bütçesi

Tek EEG tüm geçerli float32 tensör {one_gb:.2f} GB, iki EEG {2*one_gb:.2f} GB, üç 100 Hz kanal {3*one_gb:.2f} GB. Ham arşiv {raw_gb:.2f} GB. Öneri gece bazlı akış ve batch 32–64 ile ara kopyaları sınırlamak. CPU i5-1235U ve 23,7 GiB RAM. Tensör sayısı üst düzey giriş hesabıdır, aktivasyonlar ve bellekteki kopyalar dahil değildir. Ölçülmemiş örnek bütçe: tüm kohortun yaklaşık %65’i ({estimated_train:,} bölüm), 100–500 bölüm/sn, 5–10 tur ve 16 koşuda {lower:.1f}–{upper:.1f} saat. Dört kat × iki finalistle bu koşu sayısı 8’e iner, gerçek geliştirme havuzu daha küçük olur. CNN–LSTM bağlam maliyeti ayrıca ölçülür.

[Karşılaştırma CSV](eda/full_sleep_cassette/subset_comparison.csv) · [Onaysız taslak](../configs/experiment_plan.json) · [Doğrulama](../logs/stage02_1_verification.txt)
"""
    (ROOT / "reports/ASAMA_02_1_RAPORU.md").write_text(text, encoding="utf-8")
    print(json.dumps({"summary": full, "support": support, "new_files": summary["new_files"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

