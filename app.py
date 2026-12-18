"""
app.py
Streamlit UI untuk model terbaik: Skenario 5 - Chi-square + SMOTE + LSTM.
Jalankan: streamlit run app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from common import build_lstm_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SKENARIO5_DIR = os.path.join(OUTPUT_DIR, "skenario5")
DATA_PATH = os.path.join(BASE_DIR, "bank-additional-full.csv")

st.set_page_config(
    page_title="Prediksi Langganan Deposito Bank",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

KATEGORI = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
NUMERIK = [
    "age",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

:root {
    --accent: #2e8f84;
    --accent-dark: #23746b;
    --ink: #1f2d2b;
    --muted: #879492;
    --line: #e4ecea;
    --rail-a: #f1faf8;
    --rail-b: #e8f5f2;
    --card: #fbfdfd;
}

html, body, .stApp, [class*="css"] {
    font-family: 'Poppins', 'Segoe UI', sans-serif !important;
}

.stApp {
    background: linear-gradient(135deg, #d9f2ec 0%, #c3e8de 45%, #e2f4ef 100%) !important;
}

[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="stDecoration"] {
    display: none !important;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1420px !important;
    padding: 28px 24px 40px !important;
    margin: 0 auto !important;
}

/* Kartu utama dua panel */
.st-key-card {
    background: var(--card);
    border-radius: 28px;
    padding: 20px;
    border: 1px solid rgba(255, 255, 255, 0.9);
    box-shadow: 0 26px 60px rgba(22, 72, 64, 0.20), 0 4px 12px rgba(22, 72, 64, 0.07);
}

.st-key-card > div > [data-testid="stHorizontalBlock"] { align-items: stretch; }
.st-key-card > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div {
    flex: 1;
    display: flex;
    flex-direction: column;
}
.st-key-card > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] [data-testid="stLayoutWrapper"] {
    flex: 1;
    display: flex;
    flex-direction: column;
}
.st-key-card .st-key-rail { flex: 1; }

/* Panel kiri */
.st-key-rail {
    background: linear-gradient(180deg, var(--rail-a) 0%, var(--rail-b) 100%);
    border-radius: 22px;
    padding: 34px 30px 30px;
    min-height: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
}

.brand {
    color: var(--accent);
    font-size: 30px;
    font-weight: 600;
    letter-spacing: 0.4px;
    line-height: 1;
}
.brand::before {
    content: "";
    display: block;
    width: 32px;
    height: 3px;
    border-radius: 2px;
    background: var(--accent);
    margin-bottom: 7px;
}

.rail-title {
    color: var(--ink);
    font-size: 28px;
    font-weight: 600;
    margin: 38px 0 28px;
    line-height: 1.3;
}

.stepper { display: flex; flex-direction: column; }
.step {
    display: flex;
    align-items: flex-start;
    gap: 16px;
    position: relative;
    padding-bottom: 36px;
}
.step:last-child { padding-bottom: 0; }
.step:not(:last-child)::before {
    content: "";
    position: absolute;
    left: 20px;
    top: 44px;
    bottom: 2px;
    width: 2px;
    background: #d6e3e0;
}
.step.done:not(:last-child)::before { background: #8fc8bf; }
.dot {
    width: 42px;
    height: 42px;
    flex: 0 0 42px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    font-weight: 600;
    background: #e4ecea;
    color: #98a6a3;
    position: relative;
    z-index: 1;
}
.step.active .dot {
    background: var(--accent);
    color: #fff;
    box-shadow: 0 0 0 4px rgba(46, 143, 132, 0.14);
}
.step.done .dot { background: var(--accent); color: #fff; }
.step .label {
    font-size: 20px;
    color: #93a19e;
    padding-top: 8px;
    line-height: 1.35;
}
.step.active .label { color: var(--ink); font-weight: 600; }
.step.done .label { color: #5c6c69; }

.rail-footer {
    margin-top: 34px;
    padding-top: 16px;
    border-top: 1px solid #d8e6e3;
}
.rail-footer .k {
    font-size: 16px;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--accent);
    font-weight: 600;
    margin-bottom: 10px;
}
.eval-item { margin-bottom: 12px; }
.eval-item .ek {
    font-size: 16px;
    color: var(--muted);
    line-height: 1.3;
}
.eval-item .ev {
    font-size: 28px;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.25;
    letter-spacing: 0.2px;
}
.eval-note {
    font-size: 16px;
    color: var(--muted);
    margin-top: 4px;
    line-height: 1.5;
}
.rail-model {
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px dashed #d3e3df;
    font-size: 18px;
    color: #455350;
    line-height: 1.5;
}
.rail-model .ek {
    font-size: 15px;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--accent);
    font-weight: 600;
    margin-bottom: 3px;
}

/* Panel kanan */
.st-key-panel { padding: 14px 10px 4px 14px; }

.section-label {
    font-size: 16px;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    font-weight: 700;
    color: #2b3a37;
    margin: 6px 0 8px;
}
.section-label.gap { margin-top: 18px; }

/* Label dan input */
[data-testid="stWidgetLabel"] p {
    font-size: 19px !important;
    color: #7d8a88 !important;
    font-weight: 500 !important;
    margin-bottom: 1px !important;
    line-height: 1.35 !important;
}

[data-testid="stNumberInputContainer"] {
    background: #fff !important;
    border: 1px solid var(--line) !important;
    border-radius: 10px !important;
    min-height: 56px;
    box-shadow: none !important;
    overflow: hidden;
}
[data-testid="stNumberInputContainer"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(46, 143, 132, 0.12) !important;
}
[data-testid="stNumberInputField"] {
    background: transparent !important;
    color: #2b3a37 !important;
    font-size: 20px !important;
    padding: 0 14px !important;
}
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {
    background: #f7fbfa !important;
    color: #8b9896 !important;
    border: none !important;
    border-left: 1px solid #eef4f3 !important;
}
[data-testid="stNumberInputStepDown"]:hover,
[data-testid="stNumberInputStepUp"]:hover { color: var(--accent) !important; }

[data-testid="stSelectbox"] .react-aria-ComboBox > div:first-child {
    background: #fff !important;
    border: 1px solid var(--line) !important;
    border-radius: 10px !important;
    min-height: 56px;
    box-shadow: none !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox > div:first-child:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(46, 143, 132, 0.12) !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox input {
    color: #2b3a37 !important;
    font-size: 20px !important;
}

/* Form dan tombol */
[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}
[data-testid="stForm"] hr {
    border: none !important;
    border-top: 1px solid #e6eeec !important;
    margin: 16px 0 10px !important;
}
[data-testid="stFormSubmitButton"] {
    display: flex;
    justify-content: flex-end;
}
[data-testid="stFormSubmitButton"] button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 13px 48px !important;
    min-height: 0 !important;
    width: auto !important;
    box-shadow: 0 10px 20px rgba(46, 143, 132, 0.28) !important;
    transition: background 0.15s ease, transform 0.15s ease;
}
[data-testid="stFormSubmitButton"] button:hover {
    background: var(--accent-dark) !important;
    transform: translateY(-1px);
    color: #fff !important;
}
[data-testid="stFormSubmitButton"] button p {
    font-size: 20px !important;
    font-weight: 600 !important;
    color: #fff !important;
    margin: 0 !important;
}

/* Hasil prediksi */
.result-card {
    margin-top: 18px;
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 22px 24px 20px;
}
.result-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
}
.result-top .rk {
    font-size: 16px;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-weight: 700;
    color: #2b3a37;
}
.decision {
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.8px;
    padding: 4px 14px;
    border-radius: 999px;
}
.decision.yes { background: #dcefeb; color: var(--accent-dark); }
.decision.no { background: #f6efe2; color: #8a6a33; }

.result-grid {
    display: grid;
    grid-template-columns: 1.3fr 0.8fr 1fr;
    gap: 12px;
    margin-bottom: 14px;
}
.result-grid .rk {
    font-size: 16px;
    color: var(--muted);
    margin-bottom: 3px;
}
.result-grid .rv {
    font-size: 30px;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.2;
}
.bar {
    height: 6px;
    border-radius: 999px;
    background: #edf4f2;
    overflow: hidden;
    margin-bottom: 12px;
}
.bar .fill { height: 100%; border-radius: 999px; }
.bar .fill.yes { background: var(--accent); }
.bar .fill.no { background: #c9a86a; }
.result-note {
    font-size: 19px;
    line-height: 1.55;
    padding: 9px 12px;
    border-radius: 10px;
}
.result-note.yes { background: #eef8f6; color: #2c5f58; }
.result-note.no { background: #fbf6ec; color: #7a5f30; }
.result-note b { font-weight: 600; }

/* Expander informasi model */
[data-testid="stExpander"] {
    margin-top: 6px;
}
[data-testid="stExpander"] details {
    border: 1px solid var(--line) !important;
    border-radius: 10px !important;
    background: #fbfdfd !important;
}
[data-testid="stExpander"] summary {
    padding: 12px 16px !important;
}
[data-testid="stExpander"] summary p {
    font-size: 20px !important;
    font-weight: 500 !important;
    color: #3b4a47 !important;
}
.stat-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin: 4px 0 8px;
}
.stat {
    background: #f2f9f7;
    border: 1px solid #e3efec;
    border-radius: 10px;
    padding: 8px 10px;
}
.stat span {
    display: block;
    font-size: 15px;
    color: var(--muted);
    letter-spacing: 0.3px;
}
.stat b {
    display: block;
    font-size: 24px;
    color: var(--ink);
    font-weight: 600;
    margin-top: 2px;
}
.stat-note { font-size: 16px; color: var(--muted); }

.feature-list {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 18px;
    font-size: 18px;
    color: #3b4a47;
}

@media (max-width: 900px) {
    .result-grid, .stat-grid { grid-template-columns: 1fr 1fr; }
    .feature-list { grid-template-columns: 1fr; }
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def ambil_opsi_dan_rentang():
    df = pd.read_csv(DATA_PATH, sep=";")
    opsi = {}
    for col in KATEGORI:
        nilai = sorted(v for v in df[col].dropna().unique() if v != "unknown")
        opsi[col] = nilai
    rentang = {}
    for col in NUMERIK:
        rentang[col] = (
            float(df[col].min()),
            float(df[col].max()),
            float(df[col].median()),
        )
    return opsi, rentang


@st.cache_resource
def muat_model_dan_artefak():
    artefak = joblib.load(os.path.join(SKENARIO5_DIR, "preprocess.joblib"))
    # Bangun ulang arsitektur lalu muat bobot (menghindari isu kompatibilitas .h5 Keras 2 -> 3)
    model = build_lstm_model(len(artefak["selected_features"]))
    model.load_weights(os.path.join(SKENARIO5_DIR, "model.h5"))
    with open(os.path.join(SKENARIO5_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    return model, artefak, metrics


@st.cache_data
def muat_perbandingan():
    path = os.path.join(OUTPUT_DIR, "rekap_hasil.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def preprocess_input(data, artefak):
    df = pd.DataFrame([data])

    # Imputasi "unknown" dengan modus (sama seperti saat training)
    for col, modus in artefak["modes"].items():
        if col in df.columns:
            df[col] = df[col].replace("unknown", np.nan).fillna(modus)

    # One-hot encoding dan samakan urutan kolom dengan saat training
    X = pd.get_dummies(df, columns=artefak["categorical_columns"], dtype=int)
    X = X.reindex(columns=artefak["feature_columns"], fill_value=0)

    # Scaling
    X_scaled = artefak["scaler"].transform(X.values.astype("float32"))

    # Seleksi 20 fitur Chi-square
    idx = [artefak["feature_columns"].index(f) for f in artefak["selected_features"]]
    X_sel = X_scaled[:, idx]

    return X_sel.reshape(1, 1, X_sel.shape[1])


def stepper_html(aktif):
    langkah = ["Data Numerik", "Data Kategorikal", "Hasil Prediksi"]
    check = (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="3" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M5 12l5 5L20 7"/></svg>'
    )
    baris = []
    for i, nama in enumerate(langkah):
        if i < aktif:
            cls, isi = "done", check
        elif i == aktif:
            cls, isi = "active", str(i + 1)
        else:
            cls, isi = "", str(i + 1)
        baris.append(
            f'<div class="step {cls}"><div class="dot">{isi}</div>'
            f'<div class="label">{nama}</div></div>'
        )
    return '<div class="stepper">' + "".join(baris) + "</div>"


def render_rail(aktif, metrik, threshold, jumlah_fitur):
    st.markdown(
        f"""
        <div class="brand">Bank Deposito</div>
        <div class="rail-title">Prediksi Nasabah</div>
        {stepper_html(aktif)}
        <div class="rail-footer">
            <div class="k">Hasil Evaluasi (Data Test)</div>
            <div class="eval-item"><div class="ek">F1-Score</div><div class="ev">{metrik['f1_score']:.4f}</div></div>
            <div class="eval-item"><div class="ek">AUC</div><div class="ev">{metrik['auc']:.4f}</div></div>
            <div class="eval-item"><div class="ek">Accuracy</div><div class="ev">{metrik['accuracy']:.4f}</div></div>
            <div class="eval-item"><div class="ek">Recall</div><div class="ev">{metrik['recall']:.4f}</div></div>
            <div class="eval-item"><div class="ek">Precision</div><div class="ev">{metrik['precision']:.4f}</div></div>
            <div class="eval-note">Threshold optimal: {threshold:.2f} &middot; Fitur: {jumlah_fitur}</div>
        </div>
        <div class="rail-model">
            <div class="ek">Model Aktif</div>
            <b>Skenario 5</b><br>Chi-square + SMOTE + LSTM
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hasil(prob, pred, threshold):
    pct = prob * 100
    status = "yes" if pred == 1 else "no"
    label = "YES" if pred == 1 else "NO"
    if pred == 1:
        catatan = (
            f"Nasabah <b>diprediksi akan berlangganan deposito</b> "
            f"(probabilitas {pct:.2f}% &ge; threshold {threshold * 100:.0f}%)."
        )
    else:
        catatan = (
            f"Nasabah <b>diprediksi tidak berlangganan deposito</b> "
            f"(probabilitas {pct:.2f}% &lt; threshold {threshold * 100:.0f}%)."
        )
    lebar = min(max(prob, 0.0), 1.0) * 100
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-top">
                <div class="rk">Hasil Prediksi</div>
                <div class="decision {status}">{label}</div>
            </div>
            <div class="result-grid">
                <div>
                    <div class="rk">Probabilitas Langganan</div>
                    <div class="rv">{pct:.2f}%</div>
                </div>
                <div>
                    <div class="rk">Threshold</div>
                    <div class="rv">{threshold:.2f}</div>
                </div>
                <div>
                    <div class="rk">Keputusan Model</div>
                    <div class="rv">{label}</div>
                </div>
            </div>
            <div class="bar"><div class="fill {status}" style="width:{lebar:.2f}%"></div></div>
            <div class="result-note {status}">{catatan}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info(artefak, metrics, threshold):
    metrik = metrics["metrik"]

    with st.expander("Hasil Evaluasi Model (Data Uji)"):
        st.markdown(
            f"""
            <div class="stat-grid">
                <div class="stat"><span>F1-Score</span><b>{metrik['f1_score']:.4f}</b></div>
                <div class="stat"><span>AUC</span><b>{metrik['auc']:.4f}</b></div>
                <div class="stat"><span>Accuracy</span><b>{metrik['accuracy']:.4f}</b></div>
                <div class="stat"><span>Recall</span><b>{metrik['recall']:.4f}</b></div>
                <div class="stat"><span>Precision</span><b>{metrik['precision']:.4f}</b></div>
            </div>
            <div class="stat-note">Threshold optimal {threshold:.2f} &middot;
            {metrics['jumlah_fitur']} fitur terpilih Chi-square &middot;
            {metrics['epochs_dijalankan']} epoch training.</div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Perbandingan 6 Skenario"):
        df = muat_perbandingan()
        if df is not None:
            kolom = [
                "Skenario",
                "Fitur",
                "Threshold",
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score",
                "AUC",
            ]
            st.dataframe(
                df[kolom].style.format(precision=4),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Jalankan rekap_hasil.py terlebih dahulu.")

    with st.expander("20 Fitur Terpilih"):
        item = "".join(
            f"<span>{i}. {f}</span>"
            for i, f in enumerate(artefak["selected_features"], 1)
        )
        st.markdown(f'<div class="feature-list">{item}</div>', unsafe_allow_html=True)


def main():
    inject_css()
    opsi, rentang = ambil_opsi_dan_rentang()
    model, artefak, metrics = muat_model_dan_artefak()
    threshold = artefak["threshold"]
    metrik = metrics["metrik"]

    with st.container(key="card"):
        kiri, kanan = st.columns([0.85, 1.75], gap="medium")

        # ---------------- PANEL KANAN: FORM ----------------
        hasil = None
        with kanan:
            with st.container(key="panel"):
                with st.form("form_prediksi"):
                    st.markdown('<div class="section-label">Data Numerik</div>', unsafe_allow_html=True)
                    n1, n2 = st.columns(2, gap="small")
                    data = {}
                    with n1:
                        data["age"] = st.number_input(
                            "Umur (age)",
                            min_value=int(rentang["age"][0]),
                            max_value=int(rentang["age"][1]),
                            value=int(rentang["age"][2]),
                            step=1,
                        )
                        data["duration"] = st.number_input(
                            "Durasi panggilan terakhir, detik (duration)",
                            min_value=0,
                            max_value=int(rentang["duration"][1]),
                            value=int(rentang["duration"][2]),
                            step=10,
                        )
                        data["campaign"] = st.number_input(
                            "Jumlah kontak dalam kampanye ini (campaign)",
                            min_value=1,
                            max_value=int(rentang["campaign"][1]),
                            value=int(rentang["campaign"][2]),
                            step=1,
                        )
                        data["pdays"] = st.number_input(
                            "Hari sejak kontak terakhir (pdays)",
                            min_value=0,
                            max_value=999,
                            value=999,
                            step=1,
                            help="999 = belum pernah dihubungi",
                        )
                        data["previous"] = st.number_input(
                            "Jumlah kontak sebelumnya (previous)",
                            min_value=0,
                            max_value=int(rentang["previous"][1]),
                            value=int(rentang["previous"][2]),
                            step=1,
                        )
                    with n2:
                        data["emp.var.rate"] = st.number_input(
                            "Tingkat variasi kerja (emp.var.rate)",
                            min_value=rentang["emp.var.rate"][0],
                            max_value=rentang["emp.var.rate"][1],
                            value=round(rentang["emp.var.rate"][2], 2),
                            step=0.1,
                        )
                        data["cons.price.idx"] = st.number_input(
                            "Indeks harga konsumen (cons.price.idx)",
                            min_value=rentang["cons.price.idx"][0],
                            max_value=rentang["cons.price.idx"][1],
                            value=round(rentang["cons.price.idx"][2], 2),
                            step=0.01,
                        )
                        data["cons.conf.idx"] = st.number_input(
                            "Indeks kepercayaan konsumen (cons.conf.idx)",
                            min_value=rentang["cons.conf.idx"][0],
                            max_value=rentang["cons.conf.idx"][1],
                            value=round(rentang["cons.conf.idx"][2], 2),
                            step=0.1,
                        )
                        data["euribor3m"] = st.number_input(
                            "Suku bunga Euribor 3 bulan (euribor3m)",
                            min_value=rentang["euribor3m"][0],
                            max_value=rentang["euribor3m"][1],
                            value=round(rentang["euribor3m"][2], 3),
                            step=0.01,
                        )
                        data["nr.employed"] = st.number_input(
                            "Jumlah karyawan kuartalan (nr.employed)",
                            min_value=rentang["nr.employed"][0],
                            max_value=rentang["nr.employed"][1],
                            value=round(rentang["nr.employed"][2], 1),
                            step=1.0,
                        )

                    st.markdown(
                        '<div class="section-label gap">Data Kategorikal</div>',
                        unsafe_allow_html=True,
                    )
                    c1, c2 = st.columns(2, gap="small")
                    with c1:
                        data["job"] = st.selectbox("Pekerjaan (job)", opsi["job"])
                        data["marital"] = st.selectbox(
                            "Status pernikahan (marital)", opsi["marital"]
                        )
                        data["education"] = st.selectbox(
                            "Pendidikan (education)", opsi["education"]
                        )
                        data["default"] = st.selectbox(
                            "Kredit macet (default)", opsi["default"]
                        )
                        data["housing"] = st.selectbox("KPR (housing)", opsi["housing"])
                    with c2:
                        data["loan"] = st.selectbox("Pinjaman pribadi (loan)", opsi["loan"])
                        data["contact"] = st.selectbox(
                            "Tipe kontak (contact)", opsi["contact"]
                        )
                        data["month"] = st.selectbox(
                            "Bulan kontak terakhir (month)", opsi["month"]
                        )
                        data["day_of_week"] = st.selectbox(
                            "Hari kontak terakhir (day_of_week)", opsi["day_of_week"]
                        )
                        data["poutcome"] = st.selectbox(
                            "Hasil kampanye sebelumnya (poutcome)", opsi["poutcome"]
                        )

                    st.divider()
                    tombol = st.form_submit_button("Prediksi", width="content")

                if tombol:
                    X_input = preprocess_input(data, artefak)
                    prob = float(model.predict(X_input, verbose=0).ravel()[0])
                    pred = int(prob >= threshold)
                    render_hasil(prob, pred, threshold)
                    hasil = pred

                render_info(artefak, metrics, threshold)

        # ---------------- PANEL KIRI: RAIL ----------------
        with kiri:
            with st.container(key="rail"):
                render_rail(2 if hasil is not None else 0, metrik, threshold, metrics["jumlah_fitur"])


if __name__ == "__main__":
    main()
