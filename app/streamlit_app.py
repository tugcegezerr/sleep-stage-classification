"""EEG ile uyku evresi sınıflandırma — ders sunumu ve canlı demo (Aşama 08).

Çalıştırma (proje kökünde):  streamlit run app/streamlit_app.py
Renk kuralı: yalnız açık zeminler ve canlı açık tonlar; koyu dolgu yok, yazı siyah.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import inference

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["W", "N1", "N2", "N3", "REM"]
NAMES = {"W": "Uyanıklık", "N1": "N1 · hafif uyku", "N2": "N2 · uyku", "N3": "N3 · derin uyku", "REM": "REM"}
STAGE_COLORS = {"W": "#FFB000", "N1": "#FE6100", "N2": "#22A884", "N3": "#3FA9F5", "REM": "#DC267F"}
ORANGE, GREEN, SKY, MAGENTA, AMBER, GREY = "#FF8C42", "#22A884", "#7FC8F8", "#DC267F", "#FFB000", "#C9C9C9"
BAND_KEYS = ["delta", "theta", "alpha", "sigma", "beta", "gamma"]
BAND_NAMES = {"delta": "delta 0,5–4 Hz", "theta": "theta 4–8 Hz", "alpha": "alfa 8–12 Hz", "sigma": "sigma 12–15 Hz",
              "beta": "beta 15–30 Hz", "gamma": "gama 30–50 Hz"}

st.set_page_config(page_title="EEG ile uyku evresi sınıflandırma", page_icon="🌙", layout="wide")
st.markdown("""
<style>
html, body, [class*="css"], .stMarkdown, p, li, label { font-size: 21px !important; color: #000000; }
h1 { font-size: 46px !important; } h2 { font-size: 36px !important; } h3 { font-size: 28px !important; }
.block-container { padding-top: 1.6rem; max-width: 1500px; }
.card { background: #FFF4E8; border: 3px solid #FF8C42; border-radius: 16px; padding: 18px 22px; margin-bottom: 10px; }
.card.green { background: #E9F8F2; border-color: #22A884; }
.card.sky { background: #EAF6FE; border-color: #3FA9F5; }
.card.pink { background: #FDEAF3; border-color: #DC267F; }
.card .big { font-size: 44px; font-weight: 700; line-height: 1.1; }
.card .small { font-size: 19px; }
.pill { display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 600; margin: 2px 4px; }
[data-testid="stMetricValue"] { font-size: 42px !important; }
[data-testid="stMetricLabel"] p { font-size: 20px !important; }
table td, table th { font-size: 19px !important; }
button[data-baseweb="tab"] p { font-size: 21px !important; font-weight: 600; }
.lead { font-size: 22px; line-height: 1.45; border-left: 6px solid #FF8C42; padding: 4px 0 4px 16px; margin: 0 0 18px 0; }
.crumb { font-size: 17px; color: #555555; margin-bottom: -6px; }
.flow { display: flex; align-items: stretch; gap: 6px; margin: 8px 0 18px 0; }
.flow .box { flex: 1; min-width: 0; border: 3px solid; border-radius: 16px; padding: 12px 12px; overflow-wrap: break-word; hyphens: auto; }
.flow .box b { font-size: 22px; } .flow .box div { font-size: 18px; line-height: 1.35; margin-top: 4px; }
.flow .arrow { align-self: center; font-size: 28px; font-weight: 700; color: #FF8C42; }
.shape { display: inline-block; white-space: nowrap; font-family: monospace; font-size: 17px; background: #FFFFFF; border: 1px solid #BBBBBB;
         border-radius: 6px; padding: 1px 7px; margin-top: 6px; }
</style>
""", unsafe_allow_html=True)


def card(value, label, tone=""):
    st.markdown(f'<div class="card {tone}"><div class="big">{value}</div><div class="small">{label}</div></div>',
                unsafe_allow_html=True)


def lead(text):
    """One-paragraph summary under a section title: what, how, why, result."""
    st.markdown(f'<div class="lead">{text}</div>', unsafe_allow_html=True)


TONES = {"orange": ("#FFF4E8", "#FF8C42"), "green": ("#E9F8F2", "#22A884"), "sky": ("#EAF6FE", "#3FA9F5"),
         "pink": ("#FDEAF3", "#DC267F"), "amber": ("#FFF8D6", "#FFB000")}


def flow(steps, arrow="➜"):
    """Horizontal block diagram; steps = [(title, body_html, tone)]."""
    html = '<div class="flow">'
    for k, (title, body, tone) in enumerate(steps):
        bg, line = TONES[tone]
        if k:
            html += f'<div class="arrow">{arrow}</div>'
        html += f'<div class="box" style="background:{bg};border-color:{line}"><b>{title}</b><div>{body}</div></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def html_table(head, rows, widths=None, line="#FF8C42"):
    th = "".join(f'<th style="text-align:left;padding:8px 10px;border-bottom:3px solid {line}'
                 f'{";width:" + widths[i] if widths else ""}">{h}</th>' for i, h in enumerate(head))
    body = "".join(f'<tr style="background:{"#FFFFFF" if k % 2 else "#FFF9F2"}">'
                   + "".join(f'<td style="padding:8px 10px;vertical-align:top">{c}</td>' for c in row) + "</tr>"
                   for k, row in enumerate(rows))
    st.markdown(f'<table style="width:100%;border-collapse:collapse;font-size:19px"><thead><tr>{th}</tr></thead>'
                f'<tbody>{body}</tbody></table>', unsafe_allow_html=True)


def stage_pills():
    st.markdown(" ".join(f'<span class="pill" style="background:{STAGE_COLORS[k]}33;border:2px solid {STAGE_COLORS[k]}">'
                         f'{NAMES[k]}</span>' for k in LABELS), unsafe_allow_html=True)


def chart(c, height=380):
    if height is not None:
        c = c.properties(height=height)
    return (c
            .configure(background="#FFFFFF", padding={"left": 16, "right": 8, "top": 8, "bottom": 8})
            .configure_axis(labelFontSize=17, titleFontSize=18, labelColor="#000000", titleColor="#000000",
                            gridColor="#EEEEEE", domainColor="#BBBBBB", tickColor="#BBBBBB")
            .configure_legend(labelFontSize=17, titleFontSize=17, labelColor="#000000", titleColor="#000000")
            .configure_title(fontSize=21, color="#000000", anchor="start")
            .configure_view(stroke=None))


def stage_scale():
    return alt.Scale(domain=LABELS, range=[STAGE_COLORS[k] for k in LABELS])


def fmt(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",")


@st.cache_data
def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@st.cache_data
def read_csv(path):
    return pd.read_csv(ROOT / path)


@st.cache_data
def eeg_examples():
    if not inference.available():
        return None
    meta = inference.metadata()
    pick = meta[meta.valid & meta.final_role.eq("train") & meta.recording.eq(meta.recording.iloc[0])]
    rows = []
    for k, label in enumerate(LABELS):
        sel = pick[pick.label_id.eq(k)]
        if sel.empty:
            continue
        r = int(sel.row.iloc[len(sel) // 2])
        x = inference.raw_epoch(r)
        rows.append(pd.DataFrame({"saniye": np.arange(3000) / 100, "µV": x, "evre": label}))
    return pd.concat(rows)


# ---------------------------------------------------------------- bölümler
def problem():
    st.title("🌙 EEG ile uyku evresi sınıflandırma")
    st.subheader("Yapay sinir ağları dersi · proje sunumu")
    st.markdown("""
**Problem.** Uyku uzmanları bir gecelik kaydı **30 saniyelik bölümlere** ayırıp her bölüme elle bir evre verir.
Bir gece ≈ 1.000 bölüm demektir; saatler süren, yorucu ve kişiden kişiye değişen bir iş.

**Amaç.** Tek bir EEG kanalından her 30 saniyelik bölümün evresini **otomatik** tahmin eden bir sinir ağı kurmak
ve bunu **hiç görmediği kişiler** üzerinde dürüstçe ölçmek.
""")
    stage_pills()
    st.markdown(" ")
    res = read_json("experiments/stage07_final_test/test_results.json")["final_test"]
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("5", "uyku evresi (W, N1, N2, N3, REM)")
    with c2: card("78", "katılımcı · 153 gece", "sky")
    with c3: card("15.605", "parametreli CNN–LSTM", "green")
    with c4: card(fmt(res["macro_f1"]), "bağımsız test Macro-F1", "pink")
    st.subheader("Sunumun akışı")
    flow([("Veri", "Sleep-EDF, kişi bazlı<br>54 / 12 / 12 ayrım<br><i>bölüm 2–3</i>", "orange"),
          ("Model", "CNN + LSTM<br>eğitim döngüsü<br><i>bölüm 4–5</i>", "green"),
          ("Deneyler", "8 karşılaştırma<br>yalnız doğrulamada<br><i>bölüm 6–7</i>", "sky"),
          ("Test", "kilitli model<br>12 yeni kişi<br><i>bölüm 8–11</i>", "pink"),
          ("Demo", "canlı EDF puanlama<br>ve SHAP<br><i>bölüm 12</i>", "amber")])


def dataset():
    st.header("Veri seti: Sleep-EDF Expanded (Sleep Cassette)")
    lead("Kamuya açık, uzmanlarca etiketlenmiş bir uyku veri setinin tek EEG kanalını kullandık. "
         "Veriyi incelemenin en önemli bulgusu <b>sınıf dengesizliği</b> oldu; eğitim tasarımımız buna göre şekillendi.")
    st.markdown("""
- PhysioNet'te **kamuya açık** veri seti (Kemp ve ark., 2000): **78 kişi, 153 gece, 306 EDF dosyası** (≈ 3.470 saat kayıt).
- Kullandığımız kanal: **EEG Fpz–Cz, 100 Hz** → her 30 sn'lik bölüm **3.000 örnek**.
- Uzman etiketleri: W, N1, N2, N3/N4 (→ **N3** olarak birleştirildi), REM. Hareket ve puanlanmamış bölümler çıkarıldı.
""")
    dist = read_csv("reports/eda/full_sleep_cassette/class_distribution.csv")
    dist = dist[dist.scenario.isin(["Beş sınıf", "Beş sınıf + 30 dk"])].copy()
    dist["durum"] = dist.scenario.map({"Beş sınıf": "Tüm kayıt", "Beş sınıf + 30 dk": "Uykunun ±30 dk'sı"})
    c1, c2, c3 = st.columns([2, 2, 2])
    for col, name in ((c1, "Tüm kayıt"), (c2, "Uykunun ±30 dk'sı")):
        part = dist[dist.durum.eq(name)]
        bars = alt.Chart(part).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("label:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("percent:Q", title="Bölümlerin %'si", scale=alt.Scale(domain=[0, 75])),
            color=alt.Color("label:N", scale=stage_scale(), legend=None),
            tooltip=["label", alt.Tooltip("percent:Q", format=".1f"), "epochs"])
        txt = alt.Chart(part).mark_text(dy=-12, fontSize=17, color="#000000").encode(
            x=alt.X("label:N", sort=LABELS), y="percent:Q", text=alt.Text("percent:Q", format=".0f"))
        with col:
            st.altair_chart(chart((bars + txt).properties(title=name), 340), use_container_width=True)
    with c3:
        st.markdown("""
**Sınıf dengesizliği büyük sorun.**

- Tüm kayıtta bölümlerin **%69'u uyanıklık (W)**: kayıtlar uykudan saatler önce başlıyor.
- Eğitimde uykunun 30 dk öncesi/sonrası dışındaki W kırpıldı (**Wake30**).
- **N1** ve **N3** az ve öğrenmesi zor evreler.
""")
    ex = eeg_examples()
    if ex is not None:
        st.subheader("Her evreden bir 30 saniyelik EEG örneği")
        line = alt.Chart(ex).mark_line(strokeWidth=1).encode(
            x=alt.X("saniye:Q", title="saniye"), y=alt.Y("µV:Q", title="µV"),
            color=alt.Color("evre:N", scale=stage_scale(), legend=None),
            row=alt.Row("evre:N", sort=LABELS, title=None, header=alt.Header(labelFontSize=19, labelColor="#000000")))
        st.altair_chart(chart(line.properties(width=820, height=85), None))


def preprocessing():
    st.header("Ön işleme ve veri ayrımı")
    lead("Kişileri üç kümeye ayırdık ve sinyali modele hazırladık. Amaç, modelin <b>tanımadığı insanlarda</b> "
         "dürüstçe ölçülmesi: hiçbir kişi iki kümede birden yer almaz, normalizasyon yalnız eğitimden öğrenilir.")
    c1, c2, c3 = st.columns(3)
    with c1: card("54 kişi", "eğitim · 133.309 hedef bölüm (Wake30)")
    with c2: card("12 kişi", "doğrulama · 65.082 bölüm · model seçimi", "sky")
    with c3: card("12 kişi", "test · 65.377 bölüm · tek koşuda açıldı", "pink")
    st.subheader("Sinyalin modele kadar yolu")
    flow([("1 · EDF okuma", "dosyalar SHA-256 ile doğrulanır<br>etiketler 30 sn'lik bölümlere hizalanır", "orange"),
          ("2 · Kalite kapısı", "sabit / kırpılmış sinyal,<br>kayıt dışı bölümler işaretlenir", "amber"),
          ("3 · Normalizasyon", "ortalama ve std <b>yalnız eğitim</b><br>kişilerinden; diğer kümelere aynen", "green"),
          ("4 · Nedensel bağlam", "hedef + aynı gecenin <b>önceki 4</b><br>bölümü (150 sn); gelecek yok", "sky")])
    corr = read_csv("reports/data_preparation/feature_correlation.csv").set_index("feature")
    tr = {"log_delta": "log güç delta", "log_theta": "log güç theta", "log_alpha": "log güç alfa",
          "log_sigma": "log güç sigma", "log_beta": "log güç beta", "log_gamma": "log güç gama",
          "rel_delta": "oransal delta", "rel_theta": "oransal theta", "rel_alpha": "oransal alfa",
          "rel_sigma": "oransal sigma", "rel_beta": "oransal beta", "rel_gamma": "oransal gama",
          "log_var": "log varyans", "hjorth_mobility": "Hjorth hareketlilik", "hjorth_complexity": "Hjorth karmaşıklık",
          "line_length": "çizgi uzunluğu", "amp_p95": "genlik (95. yüzdelik)", "peak_freq": "tepe frekansı",
          "log_delta_beta": "log delta/beta", "log_theta_alpha": "log theta/alfa"}
    order = [tr[f] for f in corr.index]
    long = pd.DataFrame([{"a": tr[i], "b": tr[j], "r": corr.loc[i, j]} for i in corr.index for j in corr.columns])
    base = alt.Chart(long).encode(
        x=alt.X("b:N", sort=order, title=None, axis=alt.Axis(labelAngle=-45, labelFontSize=14, labelLimit=200, labelOverlap=False)),
        y=alt.Y("a:N", sort=order, title=None, axis=alt.Axis(labelFontSize=14, labelLimit=200, labelOverlap=False)))
    rect = base.mark_rect(stroke="#FFFFFF", strokeWidth=1).encode(
        color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#F7A1C4", "#FFFFFF", "#7BD389"]),
                        legend=alt.Legend(title="r", orient="right")),
        tooltip=[alt.Tooltip("a:N", title="özellik"), alt.Tooltip("b:N", title="özellik"),
                 alt.Tooltip("r:Q", format="+.2f", title="korelasyon")])
    txt = base.mark_text(fontSize=11, color="#000000").encode(text=alt.Text("r:Q", format=".1f"))
    st.subheader("Özellikler arası korelasyon matrisi")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.altair_chart(chart((rect + txt).properties(width=640), 640))
    with c2:
        st.markdown("""
**Ne gösteriyor?** Klasik modelde kullandığımız 20 elle çıkarılmış EEG özelliğinin (bant güçleri, Hjorth
parametreleri, genlik istatistikleri) birbiriyle **Pearson korelasyonu**. Köşegen 1: her özellik kendisiyle
tam ilişkili. Yeşil aynı yönde, pembe ters yönde ilişki.

**Ne görüyoruz?**
- Pek çok özellik **aynı bilgiyi tekrar ediyor**: genlik ile log varyans r = 0,94, beta ile gama gücü 0,89,
  oransal delta ile delta/beta oranı 0,88.
- Oransal delta, oransal beta ve gama ile güçlü **ters** ilişkili (−0,82, −0,69): bir bandın payı artınca diğerleri azalır.

**Neden önemli?** Elle seçilen özellikler birbirini tekrarlıyor ve sinyalin yalnız bir özetini veriyor.
CNN ise özellikleri ham EEG'den kendisi öğreniyor; bu fark klasik modele karşı kazancımızı açıklıyor
(Macro-F1 0,650 → 0,768, bölüm 9).
""")
        st.caption("Hesap: eğitim kişilerinin Wake30 bölümleri (133.309 bölüm); doğrulama ve test kişileri kullanılmadı. "
                   "Kaynak: scripts/feature_correlation.py → reports/data_preparation/feature_correlation.csv")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Kümelerin rolü**
- **Eğitim (54):** ağırlıklar ve normalizasyon istatistikleri yalnız bu kişilerden öğrenildi.
- **Doğrulama (12):** erken durdurma ve **bütün model kararları** (bağlam, mimari, kayıp, checkpoint).
- **Test (12):** model ve seçim kuralı dosyaya kilitlendikten sonra **tek koşuda** açıldı (Aşama 07).
""")
    with c2:
        st.markdown("""
**Neden böyle?**
- **Kişi bazlı ayrım:** aynı kişinin iki gecesi farklı kümelere düşseydi model kişiyi "tanıyarak" yüksek skor alırdı (veri sızıntısı).
- Ayrım yaş grubu, gece sayısı ve evre dağılımı dengelenecek şekilde 6.000 denemeyle seçildi.
- Gece başında eksik bağlam **maskelenir**; model kayıt sürerken de kullanılabilir.
- Sonradan yapılan 4 katlı çapraz doğrulama **ayrı bir ek deneydir** (bölüm 9); seçimde kullanılmadı.
""")


ARCH_LAYERS = [
    # (blok, katmanlar, çıkış boyutu, parametre, görev)
    ("Giriş", "5 bölüm × 1 kanal × 3.000 örnek", "5 × 1 × 3000", "—",
     "Hedef bölüm ve aynı gecenin önceki 4 bölümü (150 sn); eksik bağlam maskeyle işaretlenir."),
    ("CNN blok 1", "Conv1D 12 filtre, çekirdek 31, adım 4 · BatchNorm · ReLU · MaxPool 3", "12 × 250", "408",
     "Geniş çekirdek (0,31 sn) yavaş dalga ve iğcik gibi kaba dalga biçimlerini yakalar; adım 4 ve havuzlama sinyali 12 kat kısaltır."),
    ("CNN blok 2", "Conv1D 16 filtre, çekirdek 9 · BatchNorm · ReLU · MaxPool 2", "16 × 125", "1.776",
     "Birinci bloğun bulduğu desenleri birleştirerek daha soyut desenler üretir."),
    ("CNN blok 3", "Conv1D 24 filtre, çekirdek 7 · BatchNorm · ReLU", "24 × 125", "2.760",
     "Son özellik haritaları: her filtre bir dalga deseninin bölüm içindeki varlığını izler."),
    ("Özellik vektörü", "Zaman ekseninde ortalama + maksimum havuzlama", "48", "0",
     "Her bölümü 48 sayılık bir özete indirir: desen ortalamada ne kadar var (24) ve en güçlü anı (24)."),
    ("LSTM", "1 katman, 32 gizli birim, nedensel", "32", "10.496",
     "5 özetin sırasını okur; evre geçişlerini (ör. N1 → N2) ve önceki bölümleri hesaba katar."),
    ("Dropout", "p = 0,15 (yalnız eğitimde)", "32", "0",
     "Eğitimde rastgele nöronları kapatarak ezberlemeyi azaltır."),
    ("Linear + Softmax", "32 → 5", "5", "165",
     "Beş evrenin olasılığı; en yüksek olan tahmindir. Eğitimde kayıp bu çıkış üzerinden hesaplanır."),
]


def architecture():
    st.header("Model: CNN + LSTM (E06)")
    lead("Ham EEG'yi iki aşamada işleyen küçük bir ağ: <b>CNN</b> her 30 saniyelik bölümden dalga biçimi özellikleri "
         "çıkarır, <b>LSTM</b> son 5 bölümün özetini sırayla okuyup evreye karar verir. Tüm ağ uçtan uca birlikte "
         "eğitildi; toplam <b>15.605 parametre</b>.")
    st.subheader("EEG'den evreye: veri ağda nasıl ilerliyor?")
    flow([("Giriş", "5 bölüm × 30 sn<br>şimdiki + önceki 4<br><span class='shape'>5 × 1 × 3000</span>", "orange"),
          ("CNN · 3 blok", "Conv1D → BatchNorm<br>→ ReLU → MaxPool<br><span class='shape'>24 × 125</span>", "green"),
          ("Özellik vektörü", "ortalama + maks.<br>havuzlama<br><span class='shape'>5 × 48</span>", "green"),
          ("LSTM", "32 gizli birim<br>yalnız geçmiş<br><span class='shape'>32</span>", "sky"),
          ("Dropout + Linear", "p = 0,15<br>32 → 5<br><span class='shape'>5</span>", "pink"),
          ("Tahmin", "Softmax<br>W · N1 · N2 · N3 · REM", "amber")])
    st.caption("Aynı CNN (aynı ağırlıklar) 5 bölümün her birine ayrı ayrı uygulanır; LSTM bu 5 özellik vektörünü "
               "zaman sırasıyla okur ve son gizli durumu sınıflandırıcıya verir.")
    st.subheader("Katmanlar ve görevleri")
    html_table(["Blok", "Katmanlar", "Çıkış (bölüm başına)", "Parametre", "Görevi"],
               [(f"<b>{b}</b>", k, f"<span class='shape' style='margin:0'>{o}</span>", p, g)
                for b, k, o, p, g in ARCH_LAYERS]
               + [("<b>Toplam</b>", "", "", "<b>15.605</b>", "CNN 4.944 · LSTM 10.496 · çıkış 165")],
               widths=["14%", "26%", "12%", "9%", "39%"])
    st.markdown(" ")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
**Neden CNN?** Uyku iğcikleri, K-kompleksleri, yavaş dalgalar ve alfa ritmi gibi **yerel dalga biçimlerini**
filtreler ham sinyalden kendisi öğrenir; elle özellik çıkarmaya gerek kalmaz.
""")
    with c2:
        st.markdown("""
**Neden LSTM?** Uzmanlar da önceki bölümlere bakar: evreler **geçiş kuralları** izler (W → N1 → N2).
LSTM bu sıralı bağlamı taşır; bağlam eklemek Macro-F1'ı +0,048 artırdı (bölüm 7).
""")
    with c3:
        st.markdown("""
**Neden küçük ve nedensel?** Dizüstü CPU'da eğitilebilir, bir gece ≈ 10 saniyede puanlanır.
Yalnız geçmiş bölümleri gördüğü için kayıt sürerken (çevrimiçi) de kullanılabilir.
""")
    st.caption("Kaynak: src/training/pilot_cnn.py (CNN), src/training/cnn_lstm.py (LSTM ve çıkış). "
               "Boyutlar 3.000 örneklik girdi için hesaplandı; parametre sayıları kilit dosyasındaki 15.605 ile aynı.")


def training():
    st.header("Modeli nasıl eğittik?")
    lead("Her adımda 32 örneklik bir batch ağdan geçirilir, hata ölçülür ve tüm ağırlıklar hatayı azaltacak yönde "
         "güncellenir. Her epoch sonunda doğrulama kişilerinde ölçüp <b>en iyi epoch'u</b> sakladık; "
         "iyileşme durunca eğitimi kestik.")
    st.subheader("Bir eğitim adımı")
    flow([("1 · İleri yayılım", "32 örnek (her biri 5 bölüm)<br>→ CNN → LSTM → 5 skor", "orange"),
          ("2 · Kayıp", "çapraz entropi:<br>doğru evreye düşük olasılık<br>= yüksek kayıp", "amber"),
          ("3 · Geri yayılım", "kaybın her ağırlığa göre<br>gradyanı (CNN + LSTM<br>birlikte)", "green"),
          ("4 · Gradyan kırpma", "gradyan normu ≤ 1<br>ani büyük adımları önler", "sky"),
          ("5 · AdamW", "öğrenme oranı 0,001<br>weight decay 0,0001<br>→ ağırlıklar güncellenir", "pink")])
    st.caption("Bir epoch = eğitim verisinin tamamı = 4.166 adım. Ardından doğrulama ölçümü ve erken durdurma kontrolü.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Ayarlar ve gerekçeleri**
- **AdamW:** her ağırlık için uyarlanan adım boyu; weight decay büyük ağırlıkları cezalandırır (düzenlileştirme).
- **Batch 32:** dizüstü CPU belleğine sığar, gradyan yeterince kararlı.
- **Gradyan kırpma:** LSTM'lerde gradyan bazen patlar; norm 1 ile sınırlandı.
- **Tekrarlanabilirlik:** deterministik eğitim; ana deneyler (Aşama 05–06.7) **3 seed** ile tekrarlandı.
""")
    with c2:
        st.markdown("""
**Erken durdurma ve model seçimi**
- Her epoch sonunda 12 doğrulama kişisinde **Macro-F1** ölçüldü (az görülen evreleri de eşit sayar).
- En iyi skor `best.pt` olarak saklandı; son epoch değil **en iyi epoch** kullanıldı.
- 3 epoch üst üste iyileşme olmayınca eğitim durdu → ezberlemeye (overfitting) karşı koruma.
- GPU yok: tüm eğitim dizüstü CPU'da (4 iş parçacığı), bir epoch ≈ 3–4 dakika.
""")
    hist = read_json("experiments/cnn_lstm_stage06_3/E06_s20261212/evaluation.json")["history"]
    rows = [{"epoch": h["epoch"], "Macro-F1": h["macro_f1"], "kayıp": h["loss"]} for h in hist if h["kind"] == "epoch"]
    extra = read_csv("experiments/cnn_lstm_stage06_6/E06_c5_s20261212/history.csv")
    start = rows[-1]["epoch"]
    rows += [{"epoch": start + int(r.extra_epoch), "Macro-F1": r.macro_f1, "kayıp": r.loss} for r in extra.itertuples()]
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["Macro-F1"].idxmax()]
    st.subheader(f"Nihai modelin eğitim seyri (seed 20261212): en iyi epoch {int(best.epoch)}, "
                 f"sonraki 3 epoch iyileşmedi → durdu")
    base = alt.Chart(curve).encode(x=alt.X("epoch:O", title="epoch", axis=alt.Axis(labelAngle=0)))
    f1 = base.mark_line(point=alt.OverlayMarkDef(size=130, filled=True, color=ORANGE), color=ORANGE, strokeWidth=4).encode(
        y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0.70, 0.79]), title="Doğrulama Macro-F1"),
        tooltip=["epoch", alt.Tooltip("Macro-F1:Q", format=".4f")])
    star = alt.Chart(pd.DataFrame([best])).mark_point(shape="diamond", size=650, filled=True, color=MAGENTA).encode(
        x="epoch:O", y="Macro-F1:Q")
    text = alt.Chart(pd.DataFrame([best])).mark_text(dy=-28, fontSize=19, color="#000000").encode(
        x="epoch:O", y="Macro-F1:Q", text=alt.value(f"best.pt  {best['Macro-F1']:.4f}"))
    loss = base.mark_line(point=alt.OverlayMarkDef(size=110, filled=True, color=SKY), color=SKY, strokeWidth=4).encode(
        y=alt.Y("kayıp:Q", scale=alt.Scale(zero=False), title="Doğrulama kaybı (çapraz entropi)"),
        tooltip=["epoch", alt.Tooltip("kayıp:Q", format=".3f")])
    c1, c2 = st.columns(2)
    with c1: st.altair_chart(chart((f1 + star + text).properties(title="Doğrulama Macro-F1 (seçim ölçütü)"), 340),
                             use_container_width=True)
    with c2: st.altair_chart(chart(loss.properties(title="Doğrulama kaybı"), 340), use_container_width=True)
    st.caption("Epoch 1–5: uçtan uca eğitim (06.3); 6 ve sonrası: 5. epoch ağırlıklarından devam eden ek eğitim (06.6, 5 bölüm bağlam). "
               "Kayıp ve Macro-F1 her epoch dalgalanıyor; bu yüzden tek bir epoch'a değil, sabırlı erken durdurmaya güvendik.")


EXPERIMENTS = [
    ("05", "<b>Uyanıklık fazlalığı nasıl ele alınmalı?</b><br>Tek bölüm CNN: tüm veri (E01) / Wake kırpma (E02) / sınıf ağırlığı (E03)", "0,696 / 0,705 / 0,684",
     "E02 seçildi", "Fazla W kırpılınca az görülen evreler daha iyi öğrenildi; sınıf ağırlığı W ve N2'yi bozdu"),
    ("06.1", "<b>Önceki bölümleri görmek işe yarar mı?</b><br>Bağlamsız (E04-A) / 5 bölüm LSTM bağlamı (E04-B)", "0,702 / 0,750", "Bağlam eklendi",
     "+0,048; 12 doğrulama kişisinin 12'sinde de iyileşme"),
    ("06.3", "<b>CNN dondurulsun mu, tüm ağ birlikte mi eğitilsin?</b><br>Dondurulmuş CNN + LSTM (E04-B) / tüm ağ uçtan uca (E06)", "0,762 / 0,768", "E06 seçildi",
     "Uçtan uca eğitim daha yüksek; 3 seed'in 2'sinde önde"),
    ("06.4", "<b>Daha uzun eğitim ve LR düşürme fayda sağlar mı?</b><br>Ek eğitim: sabit LR / ReduceLROnPlateau", "0,768 → 0,772", "Ek eğitim tutuldu",
     "Bir seed iyileşti; iki kol aynı ağırlıkları seçti → LR zamanlayıcı elendi"),
    ("06.5", "<b>İkinci EEG kanalı bilgi katar mı?</b><br>İkinci kanal Pz–Oz eklendi", "0,767", "Elendi", "Genel skor artmadı, N3 recall düştü, eğitim yavaşladı"),
    ("06.6", "<b>Daha uzun geçmiş daha mı iyi?</b><br>Bağlam 150 sn → 300 sn (10 bölüm)", "0,7734 / 0,7726", "5 bölüm korundu",
     "+0,0008 fark gürültü içinde; eğitim 2,4× yavaş; N1 üç seed'de de düştü"),
    ("06.7-A", "<b>Az görülen N1'e ağırlık vermek yardımcı olur mu?</b><br>Sınıf ağırlıklı çapraz entropi", "0,765", "Elendi", "N1 recall ↑, precision ↓; aday geçilemedi"),
    ("06.7-B", "<b>Zor örneklere odaklanmak (Focal Loss) yardımcı olur mu?</b><br>Focal Loss (γ = 2)", "0,767", "Elendi", "Aday geçilemedi"),
]


def experiments():
    st.header("Deneyler: neyi denedik, neyi neden eledik?")
    lead("Modeli adım adım kurduk: her aşamada <b>tek bir soruyu</b> iki ya da üç kolla karşılaştırdık, "
         "kazananı bir sonraki aşamaya taşıdık. Her deney <b>3 seed</b> (20261210–20261212) ve <b>aynı 12 doğrulama "
         "kişisi</b> ile yapıldı; karar ölçütü ortalama doğrulama Macro-F1. Test kümesi hiçbir kararda kullanılmadı.")
    head = "".join(f'<th style="text-align:left;padding:8px 10px;border-bottom:3px solid #FF8C42">{h}</th>'
                   for h in ("Aşama", "Araştırma sorusu ve kollar", "Doğrulama Macro-F1", "Karar", "Neden"))
    body = ""
    for k, (stage, what, score, decision, why) in enumerate(EXPERIMENTS):
        kept = decision != "Elendi"
        pill = (f'<span class="pill" style="background:{"#E9F8F2" if kept else "#FDEAF3"};'
                f'border:2px solid {GREEN if kept else MAGENTA}">{"✅" if kept else "❌"} {decision}</span>')
        bg = "#FFFFFF" if k % 2 else "#FFF9F2"
        body += (f'<tr style="background:{bg}"><td style="padding:8px 10px;font-weight:700">{stage}</td>'
                 f'<td style="padding:8px 10px">{what}</td><td style="padding:8px 10px;white-space:nowrap">{score}</td>'
                 f'<td style="padding:8px 10px;white-space:nowrap">{pill}</td><td style="padding:8px 10px">{why}</td></tr>')
    st.markdown(f'<table style="width:100%;border-collapse:collapse;font-size:18px">'
                f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>', unsafe_allow_html=True)
    steps = pd.DataFrame([
        ("CNN (E02)", 0.7053, "doğrulama"), ("+ LSTM bağlamı (06.1)", 0.7497, "doğrulama"),
        ("E04-B (06.3)", 0.7617, "doğrulama"), ("E06 uçtan uca", 0.7681, "doğrulama"),
        ("E06 c5 · nihai aday", 0.7726, "doğrulama"),
        ("Bağımsız test", read_json("experiments/stage07_final_test/test_results.json")["final_test"]["macro_f1"], "test")],
        columns=["model", "Macro-F1", "küme"])
    bars = alt.Chart(steps).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        y2=alt.datum(0.6),
        x=alt.X("model:N", sort=list(steps.model), title=None, axis=alt.Axis(labelAngle=0, labelLimit=240)),
        y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0.6, 0.8]), title="Macro-F1", axis=alt.Axis(format=".2f")),
        color=alt.Color("küme:N", scale=alt.Scale(domain=["doğrulama", "test"], range=[SKY, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)))
    labels = alt.Chart(steps).mark_text(dy=-14, fontSize=19, color="#000000").encode(
        x=alt.X("model:N", sort=list(steps.model)), y="Macro-F1:Q", text=alt.Text("Macro-F1:Q", format=".3f"))
    st.subheader("Modelin gelişimi")
    st.altair_chart(chart(bars + labels, 380))


def final_test():
    res = read_json("experiments/stage07_final_test/test_results.json")
    seed = str(res["final_seed"])
    test, val = res["test"][seed], res["validation"][seed]
    st.header("Nihai model ve bağımsız test")
    lead("Nihai model, seçim kuralıyla birlikte <b>testten önce dosyaya kilitlendi</b>; ardından eğitimde ve seçimde "
         "hiç kullanılmamış 12 kişide <b>tek koşuda</b> ölçüldü. Bu, modelin yeni insanlara genelleme başarısının "
         "projedeki en dürüst tahminidir.")
    flow([("1 · Seçim", f"3 E06 c5 checkpoint'i<br>doğrulamada en yüksek<br>Macro-F1 → seed {seed}", "sky"),
          ("2 · Kilit", "model, checkpoint özeti,<br>kural ve ölçütler<br>configs/stage07_final.json", "amber"),
          ("3 · Denetim", "betik teste dokunmadan<br>önce kilitteki seed'i<br>ve özeti doğrular", "green"),
          ("4 · Tek koşu", f"12 kişi · 24 gece<br>{res['test_counts']['epochs']:,} bölüm".replace(",", "."), "pink")])
    c1, c2, c3, c4 = st.columns(4)
    with c1: card(fmt(test["macro_f1"]), "Test Macro-F1", "pink")
    with c2: card(fmt(test["accuracy"]), "Test accuracy")
    with c3: card(fmt(test["kappa"]), "Cohen κ (uzmanla uyum)", "green")
    s = res["three_seed_test_summary"]["macro_f1"]
    with c4: card(f"{fmt(s['mean'])} ± {fmt(s['sd'])}", "ikincil: 3 seed ortalaması", "sky")
    st.subheader("Hangi sayı neyi ölçüyor?")
    cv = read_csv("experiments/cnn_lstm_cv_rep/folds.csv")
    sweep = ROOT / "experiments/hparam_sweep_rep/summary.csv"
    vals = [res["validation"][k]["macro_f1"] for k in res["validation"]]
    rows = [("<b>Doğrulama</b> (model seçimi)", "12 doğrulama kişisi", "3 seed",
             f"{fmt(np.mean(vals), 4)} (seçilen seed {fmt(val['macro_f1'], 4)})",
             "Bütün kararlar burada verildi; test kapalıydı."),
            ("<b>Bağımsız test</b> (resmi sonuç)", "12 test kişisi, hiç görülmemiş", f"1 (kilitli seed {seed})",
             f"<b>{fmt(test['macro_f1'], 4)}</b>", "Yeni kişilere genellemenin ölçüsü; seçimden sonra tek koşu."),
            ("<b>İkincil seed karşılaştırması</b>", "aynı 12 test kişisi", "3 seed",
             f"{fmt(s['mean'], 4)} ± {fmt(s['sd'], 4)}", "Seed'e duyarlılık; seçimi değiştiremez (kilitte yazılı)."),
            ("<b>4 katlı çapraz doğrulama</b> (ek)", "78 kişi, her katta yeni test kişileri", "1 seed, kısa bütçe",
             f"{fmt(cv.macro_f1.mean())} ± {fmt(cv.macro_f1.std())}",
             "Tarifin kişi seçimine duyarlılığı; ayrı deney, resmi sonucun yerine geçmez.")]
    if sweep.is_file():
        sw = read_csv("experiments/hparam_sweep_rep/summary.csv").best_val_macro_f1
        rows.append(("<b>Hiperparametre taraması</b> (ek)", "54 / 12 ayrımı, doğrulama", "1 seed, 3 epoch",
                     f"{fmt(sw.min())} – {fmt(sw.max())}", "Ayarlara duyarlılık; nihai model değiştirilmedi."))
    html_table(["Değerlendirme", "Veri", "Seed", "Macro-F1", "Rolü"], rows, widths=["22%", "22%", "14%", "17%", "25%"])
    st.markdown(" ")
    c1, c2 = st.columns([1, 1])
    cm = np.asarray(test["confusion"], dtype=float)
    rates = cm / cm.sum(1, keepdims=True)
    heat = pd.DataFrame([{"uzman": LABELS[i], "tahmin": LABELS[j], "oran": rates[i, j], "adet": int(cm[i, j])}
                         for i in range(5) for j in range(5)])
    with c1:
        st.subheader("Karışıklık matrisi (satır = uzman)")
        base = alt.Chart(heat).encode(x=alt.X("tahmin:N", sort=LABELS, title="Model tahmini", axis=alt.Axis(labelAngle=0)),
                                      y=alt.Y("uzman:N", sort=LABELS, title="Uzman etiketi"))
        rect = base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
            color=alt.Color("oran:Q", scale=alt.Scale(domain=[0, 1], range=["#FFFFFF", "#FFE3C2", "#FFB36B", "#FF8C42"]),
                            legend=None), tooltip=["uzman", "tahmin", "adet", alt.Tooltip("oran:Q", format=".1%")])
        txt = base.mark_text(fontSize=20, color="#000000").encode(text=alt.Text("oran:Q", format=".0%"))
        st.altair_chart(chart(rect + txt, 430))
    with c2:
        st.subheader("Evre bazında F1")
        f1 = pd.DataFrame([{"evre": c["label"], "küme": k, "F1": c["f1"]}
                           for k, d in (("doğrulama", val), ("test", test)) for c in d["classes"]])
        bars = alt.Chart(f1).mark_bar().encode(
            x=alt.X("evre:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)), xOffset="küme:N",
            y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("küme:N", scale=alt.Scale(domain=["doğrulama", "test"], range=[SKY, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)))
        txt = alt.Chart(f1).mark_text(dy=-12, fontSize=14, color="#000000").encode(
            x=alt.X("evre:N", sort=LABELS), xOffset="küme:N", y="F1:Q", text=alt.Text("F1:Q", format=".2f"))
        st.altair_chart(chart(bars + txt, 430))
    st.markdown("""
- **W** neredeyse kusursuz (F1 0,98). **N2** iyi (0,81).
- **N1 en zor evre** (0,47): gerçek N1'lerin üçte biri N2 sanılıyor — N1 bir geçiş evresi, uzmanlar da en az bunda anlaşıyor.
- Doğrulamadan teste ≈ 0,04 düşüş: **yeni kişilere genellemenin** beklenen bedeli.
""")
    people = pd.DataFrame(test["participants"])
    bars = alt.Chart(people).mark_bar(color=ORANGE).encode(
        y=alt.Y("subject:N", sort="-x", title="Test kişisi"), x=alt.X("macro_f1:Q", scale=alt.Scale(domain=[0, 1]),
        title="Macro-F1"), tooltip=["subject", "epochs", alt.Tooltip("macro_f1:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"x": [test["macro_f1"]]})).mark_rule(color=MAGENTA, strokeWidth=3,
                                                                       strokeDash=[8, 5]).encode(x="x:Q")
    st.subheader("Kişi bazında test skoru (kesikli çizgi: tüm test)")
    st.altair_chart(chart(bars + rule, 420))


def sleep_report(stages):
    """Night summary from a per-epoch list of stage names (None = not scored)."""
    sleep = [i for i, x in enumerate(stages) if x not in ("W", None)]
    if not sleep:
        return {}
    onset = sleep[0]
    rem = next((i for i in range(onset, len(stages)) if stages[i] == "REM"), None)
    period = stages[onset:sleep[-1] + 1]
    out = {"Toplam uyku süresi (dk)": len(sleep) / 2,
           "Uykuya dalış (kayıttan itibaren, dk)": onset / 2,
           "REM gecikmesi (dk)": (rem - onset) / 2 if rem is not None else float("nan"),
           "Uyku içi uyanıklık (dk)": period.count("W") / 2}
    for k in ("N1", "N2", "N3", "REM"):
        out[f"{k} süresi (dk)"] = stages.count(k) / 2
    return out


def macro_f1(y, p):
    scores = []
    for k in range(5):
        tp, fp, fn = np.sum((y == k) & (p == k)), np.sum((y != k) & (p == k)), np.sum((y == k) & (p != k))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(scores))


def score_night(psg_path, hyp_path):
    import time
    t = time.perf_counter()
    x, ok, labels = inference.read_night(Path(psg_path), Path(hyp_path) if hyp_path else None)
    positions = np.flatnonzero(ok)
    probs = np.full((len(x), 5), np.nan, dtype=np.float32)
    probs[positions] = inference.predict_epochs(x, ok, positions)
    return {"x": x, "ok": ok, "labels": labels, "probs": probs, "seconds": time.perf_counter() - t}



score_archive = st.cache_resource(show_spinner="Model geceyi puanlıyor…", max_entries=4)(score_night)


@st.cache_resource(show_spinner="Model geceyi puanlıyor…", max_entries=1, scope="session")
def score_upload(psg_data, hyp_data):
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="uyku_demo_") as folder:
        psg = Path(folder) / "night-PSG.edf"
        psg.write_bytes(psg_data)
        hyp = None
        if hyp_data is not None:
            hyp = Path(folder) / "night-Hypnogram.edf"
            hyp.write_bytes(hyp_data)
        return score_night(psg, hyp)


def demo():
    st.header("Canlı demo: kaydı siz verin, model puanlasın")
    lead("Kilitli nihai model bir gecenin tamamını puanlar: otomatik uyku raporu, evre süreleri ve hipnogram. "
         "Uzman hipnogramı varsa sonuçlar uzmanla karşılaştırılır; ardından tek bir bölümün olasılıklarına ve "
         "SHAP açıklamasına inilir.")
    source = st.radio("Gece kaynağı", ["🗄️ Arşivden bir test gecesi seçeceğim", "📂 Kendi EDF dosyamı yükleyeceğim"],
                      horizontal=True)
    if source.startswith("📂"):
        c1, c2 = st.columns(2)
        with c1: up_psg = st.file_uploader("PSG kaydı (…-PSG.edf) · zorunlu", type=["edf"])
        with c2: up_hyp = st.file_uploader("Uzman hipnogramı (…-Hypnogram.edf) · isteğe bağlı", type=["edf"])
        st.caption("Sleep-EDF biçiminde bir gece: EEG Fpz–Cz, 100 Hz. Hipnogram verilirse model uzmanla karşılaştırılır. "
                   "Deneme gecesi: scripts/make_synthetic_night.py (sentetik EEG, resmi sonuçlara dahil değil).")
        if up_psg is None:
            st.info("Bir PSG dosyası yükleyin ya da yukarıdan arşivden bir test gecesi seçin.")
            return
        scorer = score_upload
        args = (up_psg.getvalue(), up_hyp.getvalue() if up_hyp is not None else None)
    else:
        missing = inference.missing_archive_files()
        if missing:
            st.warning(f"Arşiv için data/processed klasöründe eksik dosya: {', '.join(missing)}. "
                       "Veri hazırlama adımını tamamlayın veya kendi EDF dosyanızı yükleyin.")
            return
        preds = read_csv(f"experiments/stage07_final_test/test_predictions_s{inference.lock()['final_seed']}.csv")
        nights = sorted(preds.recording.unique())
        rec = st.selectbox("Test gecesi (bu 12 kişi eğitimde hiç kullanılmadı)", nights,
                           format_func=lambda r: f"{r}  ·  kişi {r[:5]}")
        psg, hyp = inference.archive_pair(rec)
        if psg is None:
            st.warning("Bu gecenin EDF dosyası yerelde yok (data/raw/sleep_edf).")
            return
        scorer = score_archive
        args = (psg, hyp)
    try:
        night = scorer(*args)
    except Exception as error:  # user files may be malformed
        st.error(f"Dosya okunamadı: {error}")
        return
    x, ok, labels, probs = night["x"], night["ok"], night["labels"], night["probs"]
    pred = np.where(ok, np.nan_to_num(probs, nan=-1).argmax(1), -1)
    model_stages = [LABELS[p] if p >= 0 else None for p in pred]
    has_expert = labels is not None
    scored = ok & (labels >= 0) if has_expert else ok

    c = st.columns(4)
    with c[0]: card(f"{len(x) * 30 / 3600:.1f} sa".replace(".", ","), f"kayıt · {len(x)} bölüm", "sky")
    with c[1]: card(f"{night['seconds']:.1f} sn".replace(".", ","), "tüm gecenin işlenme süresi (CPU)")
    if has_expert:
        y, p = labels[scored], pred[scored]
        with c[2]: card(f"%{np.mean(y == p) * 100:.1f}".replace(".", ","), "uzmanla aynı bölüm", "green")
        with c[3]: card(fmt(macro_f1(y, p)), "bu gecenin Macro-F1'ı", "pink")
    else:
        with c[2]: card(f"{int(ok.sum())}", "puanlanan bölüm", "green")
        with c[3]: card("—", "hipnogram yüklenmedi: karşılaştırma yok", "pink")

    expert_stages = [LABELS[v] if (has_expert and v >= 0 and ok[i]) else None for i, v in
                     enumerate(labels if has_expert else np.full(len(x), -1))]
    model_rep = sleep_report(model_stages)
    expert_rep = sleep_report(expert_stages) if has_expert else {}
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Otomatik uyku raporu")
        head = "<th style='text-align:left;padding:7px 10px;border-bottom:3px solid #FF8C42'>Ölçüt</th>"
        head += ("<th style='text-align:right;padding:7px 10px;border-bottom:3px solid #22A884'>Uzman</th>" if has_expert else "")
        head += "<th style='text-align:right;padding:7px 10px;border-bottom:3px solid #FF8C42'>Model</th>"
        body = ""
        for i, k in enumerate(model_rep):
            e = f"<td style='padding:7px 10px;text-align:right'>{expert_rep.get(k, float('nan')):.0f}</td>" if has_expert else ""
            body += (f"<tr style='background:{'#FFF9F2' if i % 2 == 0 else '#FFFFFF'}'><td style='padding:7px 10px'>{k}</td>"
                     f"{e}<td style='padding:7px 10px;text-align:right;font-weight:700'>{model_rep[k]:.0f}</td></tr>")
        st.markdown(f"<table style='width:100%;border-collapse:collapse;font-size:19px'><thead><tr>{head}</tr></thead>"
                    f"<tbody>{body}</tbody></table>", unsafe_allow_html=True)
    with c2:
        st.subheader("Evre süreleri (dakika)")
        srcs = (("Uzman", expert_rep), ("Model", model_rep)) if has_expert else (("Model", model_rep),)
        dur = pd.DataFrame([{"evre": k, "kaynak": s, "dk": rep[f"{k} süresi (dk)"]}
                            for k in ("N1", "N2", "N3", "REM") for s, rep in srcs])
        order = [s for s, _ in srcs]
        bars = alt.Chart(dur).mark_bar().encode(
            x=alt.X("evre:N", sort=["N1", "N2", "N3", "REM"], title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("kaynak:N", sort=order), y=alt.Y("dk:Q", title="dakika"),
            color=alt.Color("kaynak:N", scale=alt.Scale(domain=["Uzman", "Model"], range=[GREEN, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)))
        txt = alt.Chart(dur).mark_text(dy=-11, fontSize=15, color="#000000").encode(
            x=alt.X("evre:N", sort=["N1", "N2", "N3", "REM"]), xOffset=alt.XOffset("kaynak:N", sort=order),
            y="dk:Q", text=alt.Text("dk:Q", format=".0f"))
        st.altair_chart(chart(bars + txt, 330))

    hours = np.arange(len(x)) * 30 / 3600
    rows = [{"saat": hours[i], "kaynak": "Model", "evre": s} for i, s in enumerate(model_stages) if s]
    if has_expert:
        rows += [{"saat": hours[i], "kaynak": "Uzman", "evre": s} for i, s in enumerate(expert_stages) if s]
    hyp_df = pd.DataFrame(rows)
    ref = [i for i, s in enumerate(expert_stages if has_expert else model_stages) if s not in ("W", None)]
    lo, hi = (hours[ref[0]] - 0.5, hours[ref[-1]] + 0.5) if ref else (0, hours[-1])
    hyp_df = hyp_df[hyp_df.saat.between(lo, hi)]
    sources = ["Uzman", "Model"] if has_expert else ["Model"]
    plot = alt.Chart(hyp_df).mark_line(interpolate="step-after", strokeWidth=2.5).encode(
        x=alt.X("saat:Q", title="kayıt başından itibaren saat (uyku dönemi ± 30 dk)", scale=alt.Scale(domain=[lo, hi], nice=False)),
        y=alt.Y("evre:N", sort=["W", "REM", "N1", "N2", "N3"], title=None), order=alt.Order("saat:Q"),
        color=alt.Color("kaynak:N", scale=alt.Scale(domain=["Uzman", "Model"], range=[GREEN, ORANGE]), legend=None),
        row=alt.Row("kaynak:N", sort=sources, title=None, header=alt.Header(labelFontSize=20, labelColor="#000000")))
    st.subheader("Hipnogram" + (": uzman (üst) ve model (alt)" if has_expert else " (model)"))
    st.altair_chart(chart(plot.properties(width=820, height=150), None))

    st.markdown("---")
    st.subheader("🔎 Gecenin bir bölümünü inceleyin")
    st.markdown("Bir an seçin: modelin o 30 saniyelik bölüm için verdiği olasılıkları ve kararı hangi frekans "
                "bandının belirlediğini görün.")
    max_min = len(x) // 2 - 1
    default = int(lo * 60 + 60) if ref else max_min // 2
    c1, c2, c3 = st.columns(3)
    with c1: hh = st.number_input("Saat (kayıt başından)", 0, max_min // 60, min(default // 60, max_min // 60))
    with c2: mm = st.number_input("Dakika", 0, 59, default % 60)
    with c3: ss = st.selectbox("Saniye", [0, 30])
    with st.expander("🎛️ İleri analiz: sinyali değiştirip modelin tepkisini görün"):
        st.caption("Değiştirilmiş girdilerle üretilen tahminler yalnız gösterim içindir; resmi test skoruna dahil değildir.")
        c1, c2, c3 = st.columns(3)
        with c1: gain = st.slider("Sinyal genliği (çarpan)", 0.25, 3.0, 1.0, 0.25)
        with c2: noise = st.slider("Eklenen gürültü (µV, standart sapma)", 0, 60, 0, 5)
        with c3: context = st.slider("Bağlam: geriye kaç bölüm?", 1, 5, 5, help="5 = modelin eğitildiği ayar (150 sn)")
    changed = gain != 1.0 or noise > 0 or context < 5
    position = min((hh * 60 + mm) * 2 + ss // 30, len(x) - 1)
    if not ok[position]:
        st.warning("Bu anda sinyal geçersiz (kayıt dışı/kırpılmış); başka bir zaman seçin.")
        return
    rng = np.random.default_rng(position)
    jitter = {q: rng.normal(0, 1, 3000).astype(np.float32) for q in inference.context_mask(ok, position, 5)}

    def tf(sig, target):
        return sig * gain + (noise * jitter[position] if target else noise * rng.normal(0, 1, 3000).astype(np.float32))

    base = inference.predict_epochs(x, ok, [position], length=5)[0]
    mine = inference.predict_epochs(x, ok, [position], length=context, transform=tf)[0] if changed else base
    truth = LABELS[labels[position]] if has_expert and labels[position] >= 0 else None
    kinds = ["Orijinal", "Sizin ayarınız"] if changed else ["Orijinal"]
    c1, c2 = st.columns([3, 2])
    with c1:
        sig = pd.DataFrame({"saniye": np.tile(np.arange(3000) / 100, len(kinds)),
                            "µV": np.concatenate([x[position]] + ([tf(x[position], True)] if changed else [])),
                            "sinyal": sum(([k] * 3000 for k in kinds), [])})
        line = alt.Chart(sig).mark_line(strokeWidth=1.1).encode(
            x="saniye:Q", y="µV:Q", color=alt.Color("sinyal:N", scale=alt.Scale(domain=["Orijinal", "Sizin ayarınız"],
                                                                               range=[SKY, ORANGE]),
                                                    legend=alt.Legend(orient="top", title=None) if changed else None))
        st.altair_chart(chart(line.properties(title=f"{hh:02d}:{mm:02d}:{ss:02d} · EEG Fpz–Cz"), 300))
    with c2:
        pr = pd.DataFrame({"evre": LABELS * len(kinds), "olasılık": np.concatenate([base] + ([mine] if changed else [])),
                           "durum": sum(([k] * 5 for k in kinds), [])})
        enc = dict(x=alt.X("evre:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)),
                   y=alt.Y("olasılık:Q", scale=alt.Scale(domain=[0, 1.1]), axis=alt.Axis(format="%"), title="olasılık"))
        if changed:
            bars = alt.Chart(pr).mark_bar().encode(
                xOffset="durum:N", color=alt.Color("durum:N", scale=alt.Scale(domain=["Orijinal", "Sizin ayarınız"],
                                                                            range=[SKY, ORANGE]),
                                                   legend=alt.Legend(orient="top", title=None)), **enc)
        else:
            bars = alt.Chart(pr).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                color=alt.Color("evre:N", scale=stage_scale(), legend=None), **enc)
            bars += alt.Chart(pr).mark_text(dy=-12, fontSize=17, color="#000000").encode(
                x=alt.X("evre:N", sort=LABELS), y="olasılık:Q", text=alt.Text("olasılık:Q", format=".0%"))
        st.altair_chart(chart(bars.properties(title="Sınıf olasılıkları"), 300))
    verdict = f"**Model:** {NAMES[LABELS[int(base.argmax())]]} (%{base.max() * 100:.0f})"
    if changed:
        verdict += f" · **Sizin ayarınız:** {NAMES[LABELS[int(mine.argmax())]]} (%{mine.max() * 100:.0f})"
    verdict += f" · **Uzman:** {NAMES[truth]}" if truth else ""
    st.markdown(verdict)
    if noise >= 20:
        st.info("Yüksek frekanslı gürültü kas aktivitesine / uyanıklığa benzer; model bu yüzden W'ye kayabilir. "
                "Gerçek kayıtlarda elektrot teması ve artefaktlar bu yüzden önemlidir.")
    elif context < 5:
        st.info("Bağlam kısalınca model önceki bölümlerden gelen bilgiyi kaybeder; eğitimdeki ayar 5 bölümdür (150 sn).")
    elif gain != 1.0:
        st.info("Genlik değişince yavaş dalgaların büyüklüğü değişir; N3 kararı özellikle genliğe duyarlıdır.")

    st.subheader("🔍 Bu kararı hangi frekans bandı belirledi? (SHAP, orijinal sinyal)")
    phi, p_full, p_empty = inference.explain_epoch(x, ok, position)
    k = int(p_full.argmax())
    sh = pd.DataFrame({"bant": [BAND_NAMES[b] for b in BAND_KEYS], "katkı": phi[:, k]})
    bars = alt.Chart(sh).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("bant:N", sort=[BAND_NAMES[b] for b in BAND_KEYS], title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("katkı:Q", title=f"{LABELS[k]} olasılığına katkı"),
        color=alt.condition("datum.katkı > 0", alt.value(GREEN), alt.value("#F7A1C4")))
    txt = alt.Chart(sh).mark_text(align="left", dx=6, fontSize=16, color="#000000").encode(
        y=alt.Y("bant:N", sort=[BAND_NAMES[b] for b in BAND_KEYS]), x="katkı:Q", text=alt.Text("katkı:Q", format="+.2f"))
    c1, c2 = st.columns([3, 2])
    with c1: st.altair_chart(chart(bars + txt, 300))
    with c2: st.markdown(f"""
Model bu bölüme **{NAMES[LABELS[k]]}** dedi (%{p_full[k] * 100:.0f}).

- Her bant tek tek ve birlikte çıkarılarak **64 durum** denendi; katkılar kesin Shapley değerleridir.
- Yeşil bant kararı **destekliyor**, pembe bant **zayıflatıyor**.
- Tüm bantlar çıkarılınca bu olasılık %{p_empty[k] * 100:.0f}; katkıların toplamı aradaki farka eşittir.
""")


# ---------------------------------------------------------------- ek bölümler
def seed_chart(frame, value, arms, colors, title, domain, baseline=None, fmt_=".3f"):
    frame = frame.assign(seed=frame.seed.astype(str))
    bars = alt.Chart(frame).mark_bar().encode(
        x=alt.X("seed:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("kol:N", sort=arms),
        y=alt.Y(f"{value}:Q", scale=alt.Scale(domain=domain), title="Doğrulama Macro-F1"),
        y2=alt.datum(domain[0]),
        color=alt.Color("kol:N", sort=arms, scale=alt.Scale(domain=arms, range=colors),
                        legend=alt.Legend(orient="top", title=None)))
    txt = alt.Chart(frame).mark_text(dy=-11, fontSize=15, color="#000000").encode(
        x="seed:N", xOffset=alt.XOffset("kol:N", sort=arms), y=f"{value}:Q", text=alt.Text(f"{value}:Q", format=fmt_))
    layers = bars + txt
    if baseline is not None:
        layers += alt.Chart(pd.DataFrame({"y": [baseline]})).mark_rule(color=MAGENTA, strokeDash=[8, 5],
                                                                       strokeWidth=3).encode(y="y:Q")
    return chart(layers.properties(title=title), 340)


def details():
    st.header("Deney ayrıntıları: kararlar nasıl verildi?")
    lead("Her sekme bir deneyin <b>sorusunu</b>, karşılaştırılan kolların <b>seed bazında</b> doğrulama sonuçlarını ve "
         "<b>kararı</b> gösterir. Seed bazında bakmak, küçük farkların gerçek mi yoksa rastlantı mı olduğunu ayırt etmemizi sağladı.")
    tabs = st.tabs(["06.1 Bağlam", "06.3 Uçtan uca", "06.4 LR", "06.5 İkinci kanal", "06.6 Bağlam uzunluğu",
                    "06.7 Kayıp fonksiyonu"])
    with tabs[0]:
        c1, c2 = st.columns([3, 2])
        arms = ["Bağlamsız", "5 bölüm bağlam"]
        frame = pd.DataFrame({"kol": arms, "Macro-F1": [0.7018, 0.7497]})
        bars = alt.Chart(frame).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("kol:N", sort=arms, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Macro-F1:Q", scale=alt.Scale(domain=[0.6, 0.8])),
            y2=alt.datum(0.6), color=alt.Color("kol:N", scale=alt.Scale(domain=arms, range=[GREY, SKY]), legend=None))
        txt = alt.Chart(frame).mark_text(dy=-12, fontSize=18, color="#000000").encode(
            x=alt.X("kol:N", sort=arms), y="Macro-F1:Q", text=alt.Text("Macro-F1:Q", format=".3f"))
        with c1: st.altair_chart(chart(bars + txt, 330))
        with c2: st.markdown("""
**Soru:** Önceki bölümleri görmek işe yarıyor mu?

- Aynı CNN, aynı seed ve aynı adım sayısı; tek fark LSTM'e verilen **geçmiş 4 bölüm**.
- Macro-F1 **+0,048** (3 seed ortalaması).
- **12 doğrulama kişisinin 12'sinde** de iyileşme.

**Karar:** bağlam kalıcı olarak eklendi.
""")
    with tabs[1]:
        c1, c2 = st.columns([3, 2])
        frame = pd.DataFrame({"seed": [20261210, 20261211, 20261212] * 2,
                              "kol": ["Dondurulmuş CNN (E04-B)"] * 3 + ["Uçtan uca (E06)"] * 3,
                              "Macro-F1": [0.7664, 0.7601, 0.7586, 0.7709, 0.7592, 0.7743]})
        with c1: st.altair_chart(seed_chart(frame, "Macro-F1", ["Dondurulmuş CNN (E04-B)", "Uçtan uca (E06)"],
                                            [SKY, ORANGE], "5 epoch, seed bazında", [0.74, 0.79]))
        with c2: st.markdown("""
**Soru:** Önceden eğitilmiş CNN'i dondurup yalnız LSTM'i mi eğitelim, yoksa tüm ağı birlikte mi?

- E06 ortalama **0,768**, E04-B **0,762**.
- 3 seed'in 2'sinde E06 önde (fark: +0,0045, −0,0010, +0,0158).
- E06 daha yavaş ama hâlâ dizüstünde eğitilebilir.

**Karar:** tüm ağ uçtan uca (E06).
""")
    with tabs[2]:
        runs = read_csv("experiments/cnn_lstm_stage06_4/runs.csv")
        frame = runs.assign(kol=runs.arm.map({"fixed": "Sabit LR", "plateau": "ReduceLROnPlateau"}))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(seed_chart(frame, "new_f1", ["Sabit LR", "ReduceLROnPlateau"], [SKY, ORANGE],
                                            "Ek epoch'larda en iyi skor (kesikli: başlangıç ort. 0,768)",
                                            [0.74, 0.79], baseline=float(runs.baseline.mean())))
        with c2: st.markdown("""
**Soru:** Daha uzun eğitim ve öğrenme oranını düşürmek (ReduceLROnPlateau, ×0,5) skoru artırır mı?

- 06.3'ün 5. epoch ağırlıklarından en fazla 5 ek epoch eğitildi.
- Seed 20261211 iyileşti (0,759 → 0,770); diğer ikisinde başlangıç korundu → ortalama **0,768 → 0,772**.
- İki kolun seçtiği ağırlıklar **birebir aynı**: iyileşme LR düşmeden önce geldi.

**Karar:** ek eğitim tutuldu, LR zamanlayıcı elendi (faydası yok).
""")
    with tabs[3]:
        m = read_csv("experiments/cnn_lstm_stage06_5/metrics.csv")
        m = m[m.stage.eq("new")].assign(kol=lambda d: d.arm.map({"single": "Fpz–Cz", "dual": "Fpz–Cz + Pz–Oz"}))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(seed_chart(m, "macro_f1", ["Fpz–Cz", "Fpz–Cz + Pz–Oz"], [SKY, AMBER],
                                            "Ek eğitimde yeni skor", [0.72, 0.79], baseline=0.7718))
        with c2: st.markdown("""
**Soru:** İkinci EEG kanalı (Pz–Oz, arka kafa) bilgi katar mı?

- Çift kanal tek kanaldan biraz iyi (0,767 vs 0,760) ama **mevcut adayı geçemedi**.
- N3 recall 0,705 → 0,651'e düştü; adım süresi %18 arttı (40 → 47 ms).

**Karar:** tek kanal korundu — daha basit cihazla da kullanılabilir.
""")
    with tabs[4]:
        m = read_csv("experiments/cnn_lstm_stage06_6/metrics.csv")
        m = m[m.stage.eq("selected")].assign(kol=lambda d: d.arm.map({"c5": "5 bölüm (150 sn)", "c10": "10 bölüm (300 sn)"}))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(seed_chart(m, "macro_f1", ["5 bölüm (150 sn)", "10 bölüm (300 sn)"], [ORANGE, GREEN],
                                            "Seçilen checkpoint, seed bazında", [0.74, 0.79], fmt_=".4f"))
        with c2: st.markdown("""
**Soru:** Daha uzun geçmiş (5 dk) daha mı iyi?

- Ortalama fark yalnız **+0,0008** (0,7734 vs 0,7726); seed'ler arası oynamadan küçük.
- 3 seed'in **2'sinde 5 bölüm önde**; N1 F1 üç seed'de de 5 bölümde yüksek.
- 10 bölüm adım başına **2,4× yavaş** (41 → 98 ms).

**Karar:** 5 bölüm korundu → nihai aday **E06 c5**.
""")
    with tabs[5]:
        rows = []
        for stage, path, arm, label in (("06.7-A", "experiments/cnn_lstm_stage06_7a/metrics.csv", "weighted", "Sınıf ağırlıklı"),
                                        ("06.7-B", "experiments/cnn_lstm_stage06_7b/metrics.csv", "focal", "Focal Loss")):
            m = read_csv(path)
            for a, name in (("ce", "Çapraz entropi"), (arm, label)):
                sel = m[m.arm.eq(a) & m.stage.eq("new")]
                rows.append({"deney": stage, "kol": name, "Macro-F1": sel.macro_f1.mean(),
                             "N1 rec.": sel.N1_recall.mean(), "N1 prec.": sel.N1_precision.mean()})
        table = pd.DataFrame(rows)
        long = table.melt(id_vars=["deney", "kol"], value_vars=["Macro-F1", "N1 rec.", "N1 prec."],
                          var_name="ölçüt", value_name="değer")
        bars = alt.Chart(long).mark_bar().encode(
            x=alt.X("ölçüt:N", title=None, sort=["Macro-F1", "N1 rec.", "N1 prec."], axis=alt.Axis(labelAngle=0)),
            xOffset="kol:N",
            y=alt.Y("değer:Q", scale=alt.Scale(domain=[0, 0.9])),
            color=alt.Color("kol:N", scale=alt.Scale(domain=["Çapraz entropi", "Sınıf ağırlıklı", "Focal Loss"],
                                                     range=[SKY, AMBER, MAGENTA]), legend=alt.Legend(orient="top", title=None)),
            column=alt.Column("deney:N", title=None, header=alt.Header(labelFontSize=19, labelColor="#000000")))
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(chart(bars.properties(width=185, height=300), None))
        with c2: st.markdown("""
**Soru:** Az görülen N1'e daha çok ağırlık vermek yardımcı olur mu?

- Sınıf ağırlığı N1 recall'ı **0,46 → 0,63** çıkardı ama precision 0,49 → 0,39'a düştü: W→N1 hatası **848 → 2.003**, N2→N1 626 → 1.199 (seed başına).
- Focal Loss N1'i neredeyse değiştirmedi (recall 0,46).
- İkisi de mevcut adayın (0,7726) altında kaldı.

**Karar:** ikisi de elendi; standart çapraz entropi korundu.
""")


def extra():
    st.header("Ek deneyler: modeli başka açılardan sınamak")
    lead("Ana sonuçtan sonra üç soru sorduk: sonuç <b>şanslı bir kişi ayrımından</b> mı geliyor (çapraz doğrulama), "
         "derin öğrenme <b>klasik bir yönteme</b> göre ne kazandırıyor, model <b>ayarlara</b> ne kadar duyarlı?")
    st.info("Bu deneyler nihai modeli ve resmi test sonucunu (0,737) **değiştirmez**; Streamlit ve demo kilitli modeli kullanır.")
    tabs = st.tabs(["4 katlı çapraz doğrulama", "Klasik modelle karşılaştırma", "Hiperparametre taraması"])
    cv = read_csv("experiments/cnn_lstm_cv_rep/folds.csv")
    bl = read_csv("experiments/baseline_cv_rep/folds.csv")
    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        with c1: card(f"{fmt(cv.macro_f1.mean())} ± {fmt(cv.macro_f1.std())}", "Macro-F1 · 4 test katı ortalaması", "pink")
        with c2: card(fmt(cv.accuracy.mean()), "accuracy")
        with c3: card(fmt(cv.kappa.mean()), "Cohen κ", "green")
        table = cv[["fold", "test_subjects", "test_epochs", "epochs_trained", "macro_f1", "accuracy", "kappa"]].copy()
        table.columns = ["Kat", "Test kişisi", "Test bölümü", "Eğitilen epoch", "Macro-F1", "Accuracy", "κ"]
        st.dataframe(table.style.format({"Macro-F1": "{:.3f}", "Accuracy": "{:.3f}", "κ": "{:.3f}",
                                         "Test bölümü": "{:,}"}), hide_index=True, use_container_width=True)
        st.markdown("""
**Nasıl yapıldı?** 78 kişinin hepsi 4 kata ayrıldı. Her katta 19–20 kişi test, kalanlardan 10 kişi erken durdurma
için iç doğrulama, 48–49 kişi eğitim oldu. Modeller **sıfırdan** başladı; normalizasyon her katta yalnız o katın
eğitim kişilerinden hesaplandı. Bütçe kısaltıldı (en fazla 5 epoch, sabır 2).

**Nasıl yorumlanmalı?** Katlar arası fark küçük (SS 0,008): sonuç kişi seçimine fazla duyarlı değil.
Ancak bu **ayrı bir deneydir**: orijinal 12 test kişisi bazı katlarda eğitime girer ve E06 c5 tarifi seçilirken
kullanılan 12 doğrulama kişisi bazı test katlarında yer alır. Bu yüzden 0,768 resmi test sonucunun yerine geçmez;
iki sayı farklı ayrım ve bütçelerden geldiği için birbiriyle doğrudan kıyaslanmaz.
""")
    with tabs[1]:
        rows = []
        for name, t in (("CNN–LSTM", cv), ("Klasik model", bl)):
            rows.append({"model": name, "ölçüt": "Macro-F1", "değer": t.macro_f1.mean()})
            rows += [{"model": name, "ölçüt": c, "değer": t[f"{c}_f1"].mean()} for c in LABELS]
        frame = pd.DataFrame(rows)
        models = ["CNN–LSTM", "Klasik model"]
        bars = alt.Chart(frame).mark_bar().encode(
            x=alt.X("ölçüt:N", sort=["Macro-F1"] + LABELS, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N", sort=models), y=alt.Y("değer:Q", title="F1 (4 kat ort.)", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("model:N", sort=models, scale=alt.Scale(domain=models, range=[ORANGE, SKY]),
                            legend=alt.Legend(orient="top", title=None)))
        txt = alt.Chart(frame).mark_text(dy=-11, fontSize=14, color="#000000").encode(
            x=alt.X("ölçüt:N", sort=["Macro-F1"] + LABELS), xOffset=alt.XOffset("model:N", sort=models),
            y="değer:Q", text=alt.Text("değer:Q", format=".2f"))
        paired = read_csv("experiments/cnn_lstm_cv_rep/paired_vs_baseline.csv")
        better = int((paired.macro_f1_cnn_lstm > paired.macro_f1_baseline).sum())
        dots = alt.Chart(paired).mark_circle(size=90, color=ORANGE, stroke="#555555", strokeWidth=1).encode(
            x=alt.X("macro_f1_baseline:Q", title="Klasik model Macro-F1", scale=alt.Scale(domain=[0.3, 0.9])),
            y=alt.Y("macro_f1_cnn_lstm:Q", title="CNN–LSTM Macro-F1", scale=alt.Scale(domain=[0.3, 0.9])),
            tooltip=["subject", alt.Tooltip("macro_f1_cnn_lstm:Q", format=".3f"), alt.Tooltip("macro_f1_baseline:Q", format=".3f")])
        diag = alt.Chart(pd.DataFrame({"a": [0.3, 0.9]})).mark_line(color="#F7A1C4", strokeDash=[8, 5], strokeWidth=3).encode(
            x="a:Q", y="a:Q")
        c1, c2 = st.columns([3, 2])
        with c1: st.altair_chart(chart(bars + txt, 360))
        with c2: st.altair_chart(chart((dots + diag).properties(title=f"{better}/78 kişide CNN–LSTM üstün"), 360))
        st.markdown(f"""
**Klasik model:** her bölümden elle 20 özellik (6 bandın gücü, Hjorth parametreleri, genlik istatistikleri),
aynı 5 bölümlük geçmiş bağlam, çok sınıflı lojistik regresyon; aynı katlar, aynı iç doğrulama ve aynı test kuralları.

**Sonuç:** CNN–LSTM {fmt(cv.macro_f1.mean())}, klasik model {fmt(bl.macro_f1.mean())}. Kişi başına ortalama fark
+0,125, eşleştirilmiş Wilcoxon testi p = 2,9·10⁻¹⁴. En büyük fark **N1** (0,44 vs 0,25) ve **REM** (0,77 vs 0,54):
elle seçilen bant güçleri bu evrelerin örüntülerini yakalamakta zorlanıyor.
""")
    with tabs[2]:
        path = ROOT / "experiments/hparam_sweep_rep/summary.csv"
        if not path.is_file():
            st.warning("Hiperparametre taraması henüz tamamlanmadı; sonuçlar bitince burada görünecek.")
        else:
            summ = read_csv("experiments/hparam_sweep_rep/summary.csv")
            curves = read_csv("experiments/hparam_sweep_rep/curves.csv")
            show = summ[["arm", "learning_rate", "hidden_size", "dropout", "parameters", "best_val_macro_f1",
                         "final_train_loss", "final_val_loss"]].copy()
            show.columns = ["Kol", "LR", "LSTM", "Dropout", "Param.", "En iyi F1", "Eğitim kaybı", "Doğr. kaybı"]
            st.dataframe(show.style.format({"LR": "{:g}", "Dropout": "{:g}", "Param.": "{:,}", "En iyi F1": "{:.4f}",
                                            "Eğitim kaybı": "{:.3f}", "Doğr. kaybı": "{:.3f}"}),
                         hide_index=True, use_container_width=True)
            long = curves.melt(id_vars=["arm", "epoch"], value_vars=["train_loss", "val_loss"], var_name="küme",
                               value_name="kayıp").replace({"train_loss": "eğitim", "val_loss": "doğrulama"})
            lines = alt.Chart(long).mark_line(point=True, strokeWidth=3).encode(
                x=alt.X("epoch:O", axis=alt.Axis(labelAngle=0)), y=alt.Y("kayıp:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("küme:N", scale=alt.Scale(domain=["eğitim", "doğrulama"], range=[ORANGE, SKY]),
                                legend=alt.Legend(orient="top", title=None)),
                facet=alt.Facet("arm:N", columns=4, title=None, sort=list(summ.arm),
                                header=alt.Header(labelFontSize=18, labelColor="#000000")))
            st.subheader("Öğrenme eğrileri (her kol)")
            st.altair_chart(chart(lines.properties(width=185, height=150), None))
            st.markdown("""
**Nasıl yapıldı?** Öğrenme oranı, LSTM boyutu ve dropout referansın (1e-3, 32, 0,15) çevresinde **tek tek**
değiştirildi; orijinal 54/12 ayrımı, tek seed, 3 epoch. Bu, sınırlı bir **duyarlılık deneyidir**; nihai model buna
göre değiştirilmedi.

- **Öğrenme oranı en etkili ayar:** 3e-4 bu bütçede yavaş öğrendi (0,737).
- Diğer kollar referansın (0,764) 0,01 yakınında: tek seed'de bu fark seed'ler arası oynama kadar, anlamlı sayılmaz.
- 4 kat büyük LSTM (h64) daha iyi değil: küçük model yeterli.
- Eğitim kaybı düzenli azaldı; doğrulama kaybında kalıcı bir ayrışma yok. 2. epoch'taki ortak düşüş, erken durdurmanın
  sabırla (3 epoch) yapılmasının nedeni.
- Doğrulama kaybının eğitimden düşük olması beklenen bir durum: eğitimde kolay W bölümleri kırpıldı (Wake30),
  dropout yalnız eğitimde açık.
""")


def explainability():
    st.header("Açıklanabilirlik: model neye bakıyor? (SHAP)")
    lead("Doğru tahmin yetmez; modelin <b>doğru nedenlerle</b> karar verip vermediğini de görmek istedik. "
         "Her frekans bandının bir karara ne kadar katkı yaptığını Shapley değerleriyle ölçtük.")
    st.markdown("""
**Yöntem.** EEG'yi uzmanların kullandığı 6 frekans bandına ayırdık. Bir bandı "çıkarmak", o bandın frekanslarını
5 bağlam bölümünün hepsinden silmek demek. 6 bandın **64 olası alt kümesinin hepsi** denendiği için Shapley
değerleri yaklaşık değil, **kesin**. Her bölümde katkıların toplamı, "tüm bantlar" ile "hiç bant yok" arasındaki
olasılık farkına eşit çıktı.
""")
    choice = st.radio("Açıklanan model", ["Nihai model (demodaki) · 12 doğrulama kişisi, 400 bölüm",
                                         "4 katlı çapraz doğrulama modelleri · katın test kişileri, 800 bölüm"],
                      horizontal=True)
    path = ("experiments/shap_final_model/mean_shap_by_class.csv" if choice.startswith("Nihai")
            else "experiments/shap_cv_rep/mean_shap_by_class.csv")
    table = read_csv(path).set_index("label")
    short = {"delta": "delta", "theta": "theta", "alpha": "alfa", "sigma": "sigma", "beta": "beta", "gamma": "gama"}
    heat = pd.DataFrame([{"evre": e, "bant": short[b], "aralık": BAND_NAMES[b], "katkı": table.loc[e, b]}
                         for e in LABELS for b in BAND_KEYS])
    order = [short[b] for b in BAND_KEYS]
    base = alt.Chart(heat).encode(x=alt.X("bant:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                                  y=alt.Y("evre:N", sort=LABELS, title="Uzman etiketi"))
    rect = base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
        color=alt.Color("katkı:Q", scale=alt.Scale(domain=[-0.8, 0, 0.8], range=["#F7A1C4", "#FFFFFF", "#7BD389"]),
                        legend=alt.Legend(title="katkı")))
    txt = base.mark_text(fontSize=20, color="#000000").encode(text=alt.Text("katkı:Q", format="+.2f"))
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Her bandın, doğru evrenin olasılığına ortalama katkısı")
        st.altair_chart(chart((rect + txt).properties(width=560), 400))
        st.caption("Bantlar: delta 0,5–4 · theta 4–8 · alfa 8–12 · sigma 12–15 · beta 15–30 · gama 30–50 Hz")
    with c2:
        st.markdown("""
**Ne görüyoruz?**
- **N3 → delta** (≈ +0,77): derin uyku yavaş dalgalarla tanımlanır.
- **N2 → delta + sigma**: sigma (12–15 Hz) uyku iğciklerinin bandıdır.
- **REM → theta** (≈ +0,45–0,49).
- **W → alfa, beta, gama** ve bir miktar delta; delta katkısı alın elektrodundaki göz hareketlerinden
  gelebilir (olası açıklama, bu analizle kanıtlanmadı).
- **N1** için baskın bir bant yok: modelin N1'de zayıf olmasıyla uyumlu.

**Sınır:** SHAP modelin hangi bantlara dayandığını gösterir; kararın klinik olarak doğru olduğunu tek başına kanıtlamaz.
İki model grubunun deseni aynı çıktı.
""")
    st.caption("Canlı demoda seçtiğiniz her bölüm için aynı açıklama anında hesaplanır.")


def reproducibility():
    st.header("Tekrarlanabilirlik ve hesaplama maliyeti")
    lead("Sonuçların bir kerelik şans olmadığını göstermek için veri dosyalarını, ara çıktıları ve ağırlıkları "
         "özetleriyle doğruladık ve nihai adayı başka bir bilgisayarda yeniden ürettik.")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: card("306 / 306", "EDF dosyası SHA-256 ile doğrulandı")
    with c2: card("100 / 100", "06.3 çıktı dosyasının SHA-256 özeti eşleşti", "green")
    with c3: card("12 / 12", "06.3 ağırlığı (6 koşu × en iyi/son) yüklenip çalıştırıldı", "green")
    with c4: card("3 / 3", "nihai aday doğrulama skoru birebir aynı", "sky")
    with c5: card("2.700 / 2.700", "EDF'den canlı tahmin = kayıtlı test tahmini", "pink")
    st.markdown("""
**Ek karşılaştırma (farklı protokol).** 06.4'te ek eğitim, 06.3'ün 5. epoch ağırlıklarından yeni bir AdamW ile
devam ediyordu. Biz aynı soruyu **sıfırdan 10 epoch** eğitimle, başka bir bilgisayarda sorduk. Kontrol edilen seed'lerde
(20261211, 20261212) ilk 5 epoch 06.3 koşularıyla **birebir aynı** çıktı (deterministik eğitim).
""")
    rep = pd.DataFrame({"Seed": ["20261210", "20261211", "20261212", "Ortalama"],
                        "Sabit LR (C10)": ["0,7630", "0,7689", "0,7743", "0,7687 ± 0,0057"],
                        "ReduceLROnPlateau (P10)": ["0,7676", "0,7689", "0,7743", "0,7703 ± 0,0036"],
                        "Fpz–Cz + Pz–Oz (D2)": ["0,7655", "0,7674", "0,7597", "0,7642 ± 0,0040"]})
    st.table(rep.set_index("Seed"))
    st.markdown("""
Farklı başlangıç protokolünde de aynı kararlar desteklendi: plateau ile sabit LR arasındaki fark seed'ler arası
oynamanın içinde (plateau, 2 epoch üst üste iyileşme olmazsa LR'yi yarıya indirir); ikinci kanal bu ayarlarda tek
kanalı geçmedi.

**Maliyet.** Tüm eğitimler GPU olmadan, dizüstü CPU'da (4 iş parçacığı) yapıldı. Bir E06 epoch'u ≈ 3–4 dakika;
06.6'daki bağlam karşılaştırması tek başına ≈ 2 saat CPU sürdü. Model küçük olduğu için bir gecenin
tamamı **≈ 10 saniyede** puanlanıyor.
""")


def conclusion():
    st.header("Sonuç ve sınırlılıklar")
    lead("Tek EEG kanalından beş uyku evresini tahmin eden küçük, nedensel bir CNN–LSTM kurduk ve hiç görmediği "
         "12 kişide <b>Macro-F1 0,737</b> elde ettik. En büyük açık, uzmanların da en az anlaştığı <b>N1</b> evresi.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("✅ Ne başardık")
        st.markdown("""
- Tek EEG kanalından 5 evreyi tahmin eden **15.605 parametreli nedensel CNN–LSTM**.
- Hiç görülmemiş 12 kişide **Macro-F1 0,737, accuracy 0,90, κ 0,80**.
- Her karar 3 seed ile, **yalnız doğrulamada** verildi; nihai checkpoint testten önce seçildi.
- LR zamanlayıcı, ikinci kanal, uzun bağlam, sınıf ağırlığı ve Focal Loss denendi; fayda göstermedikleri için gerekçesiyle elendi.
- Nihai adayın doğrulama skorları başka bir bilgisayarda **birebir yeniden üretildi**.
- Ek deneyler: 4 katlı çapraz doğrulama (0,768 ± 0,008), klasik modele karşı 78 kişinin 76'sında üstünlük, SHAP ile bant düzeyinde açıklama.
""")
    with c2:
        st.subheader("⚠️ Sınırlılıklar")
        st.markdown("""
- **N1** hâlâ zayıf (F1 0,47).
- Tek kanal ve tek veri seti (Sleep Cassette, sağlıklı yetişkinler).
- Resmi test yalnız 12 kişi; Macro-F1 kişiye göre 0,54–0,83 arasında değişiyor.
- Çapraz doğrulama kısaltılmış bütçeyle yapıldı ve tarif seçiminde kullanılan doğrulama kişileri bazı test katlarında yer alıyor.
- **Klinik kullanım için değil**, ders/araştırma gösterimi.

**Gelecek:** tam bütçeli iç içe çapraz doğrulama, daha çok kanal ve veri seti, N1 için hedefli yöntemler, gerçek zamanlı akış.
""")
    with st.expander("📚 Kaynakça"):
        st.markdown((ROOT / "reports/KAYNAKCA.md").read_text(encoding="utf-8"))
    st.success("Teşekkürler · Sorular?")


SECTIONS = [("Problem ve amaç", problem), ("Veri seti", dataset), ("Ön işleme ve ayrım", preprocessing),
            ("Model mimarisi", architecture), ("Eğitim ve erken durdurma", training),
            ("Deneyler ve elenenler", experiments), ("Deney ayrıntıları", details), ("Nihai model ve test", final_test),
            ("Ek deneyler", extra), ("Açıklanabilirlik (SHAP)", explainability), ("Tekrarlanabilirlik", reproducibility),
            ("Canlı demo", demo), ("Sonuç ve gelecek", conclusion)]
GROUPS = [("GİRİŞ VE VERİ", range(0, 3)), ("YAPAY SİNİR AĞI VE EĞİTİM", range(3, 5)),
          ("DENEYLER VE DEĞERLENDİRME", range(5, 9)), ("AÇIKLANABİLİRLİK VE UYGULAMA", range(9, 13))]
names = [f"{k + 1:02d} {n}" for k, (n, _) in enumerate(SECTIONS)]
st.session_state.setdefault("page", 0)


def go(k):
    st.session_state.page = max(0, min(len(names) - 1, k))


current = st.session_state.page
with st.sidebar:
    st.markdown("## 🌙 Sunum")
    st.markdown(f"""<style>
section[data-testid="stSidebar"] [class*="st-key-nav"] button {{ justify-content: flex-start; padding: 5px 12px;
    border-radius: 8px; min-height: 0; width: 100%; }}
section[data-testid="stSidebar"] [class*="st-key-nav"] button > div {{ width: 100%; justify-content: flex-start !important; }}
section[data-testid="stSidebar"] [class*="st-key-nav"] button [data-testid="stMarkdownContainer"] {{ width: 100%; }}
section[data-testid="stSidebar"] [class*="st-key-nav"] button p {{ font-size: 19px !important; color: #000000;
    text-align: left !important; }}
section[data-testid="stSidebar"] [class*="st-key-nav"] button:hover {{ background: #FFF4E8; }}
section[data-testid="stSidebar"] .st-key-nav{current} button {{ background: #EAF6FE; }}
section[data-testid="stSidebar"] .st-key-nav{current} button p {{ font-weight: 700; }}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 0.1rem; }}
section[data-testid="stSidebar"] .navhead {{
    font-size: 15px; font-weight: 700; letter-spacing: 0.08em; color: #555555;
    padding: 12px 0 6px 12px; line-height: 1.5; overflow-wrap: anywhere;
}}
</style>""", unsafe_allow_html=True)
    for title, members in GROUPS:
        st.html(f'<div class="navhead">{title}</div>')
        for k in members:
            st.button(names[k], key=f"nav{k}", type="tertiary", on_click=go, args=(k,), use_container_width=True)
st.markdown(f'<div class="crumb">Bölüm {current + 1} / {len(names)}</div>', unsafe_allow_html=True)
SECTIONS[current][1]()
st.markdown("---")
p, mid, n = st.columns([2, 3, 2])
p.button("◀ " + (names[current - 1] if current else "Önceki"), use_container_width=True, disabled=current == 0,
         on_click=go, args=(current - 1,))
mid.markdown(f'<div class="crumb" style="text-align:center;margin-top:8px">{current + 1} / {len(names)}</div>',
             unsafe_allow_html=True)
n.button((names[current + 1] if current < len(names) - 1 else "Sonraki") + " ▶", use_container_width=True,
         disabled=current == len(names) - 1, on_click=go, args=(current + 1,))
if st.session_state.get("_shown_section") != current:
    st.session_state._shown_section = current
    import streamlit.components.v1 as components
    components.html(
        "<script>/* " + str(current) + " */ const d = window.parent.document;"
        "for (const sel of ['[data-testid=\"stMain\"]', '[data-testid=\"stAppViewContainer\"]', 'section.main', '.main'])"
        "{ const e = d.querySelector(sel); if (e) { e.scrollTop = 0; } } window.parent.scrollTo(0, 0);</script>",
        height=0)
