"""Aşama 01 grafikleri Türkçe etiketlerle kaydedilir."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from validate_dataset import LABELS


def render(output, rec, subjects, channels, counts, labels, examples, spectra, annotations, *, example_recording=None):
    example_recording = example_recording or rec.iloc[0].recording
    def save(name, fig):
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    original = labels[labels.scenario == "Orijinal"]
    for suffix, column, unit in (("adet", "epochs", "30 saniyelik bölüm"),
                                 ("yuzde", "percent", "Pay (%)")):
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(original.label, original[column])
        ax.set(title=f"Orijinal etiketlerin dağılımı · {unit}", xlabel="Etiket", ylabel=unit)
        ax.tick_params(axis="x", rotation=25)
        save(f"01_etiket_{suffix}", fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(subjects.subject, subjects.recordings)
    ax.set(title="Katılımcı başına kayıt", xlabel="Katılımcı", ylabel="Gece sayısı")
    ax.tick_params(axis="x", rotation=45)
    save("02_gece_sayisi", fig)
    fig, ax = plt.subplots()
    ax.hist(rec.hours, bins=12)
    ax.set(title="Kayıt sürelerinin dağılımı", xlabel="Kayıt süresi (saat)", ylabel="Gece sayısı")
    save("03_kayit_sureleri", fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    data = counts[counts.scenario == "Orijinal"].pivot_table(
        index="subject", columns="label", values="epochs", aggfunc="sum", fill_value=0)
    data.plot.bar(stacked=True, ax=ax, colormap="tab20")
    ax.set(title="Katılımcıya göre orijinal uyku evreleri", xlabel="Katılımcı", ylabel="30 saniyelik bölüm")
    ax.legend(title="Etiket", bbox_to_anchor=(1, 1))
    save("04_katilimci_evre", fig)

    if examples:
        fig, axes = plt.subplots(len(examples), 1, figsize=(11, 2 * len(examples)), squeeze=False)
        for ax, (label, (night, start, hz, values)) in zip(axes[:, 0], examples.items()):
            ax.plot(np.arange(len(values)) / hz, values, linewidth=0.65)
            ax.set(title=f"{label} · {night} · başlangıç {start} sn",
                   xlabel="Bölüm içi zaman (sn)", ylabel="Genlik (µV)")
        fig.suptitle("Fpz–Cz EEG · gerçek 30 saniyelik örnekler")
        save("05_eeg_evre_ornekleri", fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    order = list(reversed(LABELS))
    for start, duration, label in annotations:
        if label in order:
            y = order.index(label)
            ax.hlines(y, start / 3600, (start + duration) / 3600, linewidth=2)
    ax.set(title=f"Örnek hipnogram · {example_recording}",
           xlabel="PSG başlangıcından itibaren (saat)", ylabel="Orijinal etiket",
           yticks=range(len(order)), yticklabels=order)
    save("06_hipnogram", fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    freq = channels.groupby(["channel", "hz"]).size().unstack(fill_value=0)
    freq.plot.bar(ax=ax)
    ax.set(title="Kanallar ve EDF başlığındaki özgün örnekleme hızı",
           xlabel="EDF kanalı", ylabel="Gece sayısı")
    ax.legend(title="Hz")
    ax.tick_params(axis="x", rotation=25)
    save("07_kanal_hizlari", fig)

    if spectra:
        fig, axes = plt.subplots(len(spectra), 1, figsize=(9, 2.2 * len(spectra)), squeeze=False)
        for ax, (channel, (frequency, power, unit)) in zip(axes[:, 0], spectra.items()):
            mask = (frequency > 0) & (power > 0)
            ax.semilogy(frequency[mask], power[mask])
            ax.set(title=channel, xlabel="Frekans (Hz)", ylabel=f"Güç ({unit}²/Hz)")
        fig.suptitle(f"Welch güç spektral yoğunluğu · {example_recording}")
        save("08_guc_spektrumu", fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    validity = labels[labels.scenario == "Etiket geçerliliği"]
    ax.bar(validity.label, validity.epochs)
    ax.set(title="Kullanılabilir evre etiketleri ve dışlama nedenleri",
           xlabel="Etiket durumu", ylabel="30 saniyelik bölüm")
    save("09_etiket_gecerliligi", fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    comparison = labels[labels.scenario.isin(("Beş sınıf", "Beş sınıf + 30 dk"))]
    comparison.pivot(index="label", columns="scenario", values="percent").reindex(
        ["W", "N1", "N2", "N3", "REM"]).plot.bar(ax=ax)
    ax.set(title="Beş sınıflı senaryoda 30 dakika uyanıklık payı etkisi",
           xlabel="Senaryo sınıfı", ylabel="Senaryo içindeki pay (%)")
    ax.legend(title="Senaryo")
    save("10_kirpmali_senaryo", fig)
