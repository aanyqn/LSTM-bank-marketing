"""
app.py
Streamlit UI untuk model terbaik: Skenario 5 - Chi-square + SMOTE + LSTM.
Jalankan: streamlit run app.py
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import tensorflow as tf

from common import build_lstm_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SKENARIO5_DIR = os.path.join(OUTPUT_DIR, "skenario5")
DATA_PATH = os.path.join(BASE_DIR, "bank-additional-full.csv")

st.set_page_config(
    page_title="Prediksi Langganan Deposito Bank",
    page_icon="🏦",
    layout="wide",
)

KATEGORI = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIK = [
    "age", "duration", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed",
]


@st.cache_data
def ambil_opsi_dan_rentang():
    df = pd.read_csv(DATA_PATH, sep=";")
    opsi = {}
    for col in KATEGORI:
        nilai = sorted(v for v in df[col].dropna().unique() if v != "unknown")
        opsi[col] = nilai
    rentang = {}
    for col in NUMERIK:
        rentang[col] = (float(df[col].min()), float(df[col].max()), float(df[col].median()))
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


def main():
    opsi, rentang = ambil_opsi_dan_rentang()
    model, artefak, metrics = muat_model_dan_artefak()
    threshold = artefak["threshold"]
    metrik = metrics["metrik"]

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("🏦 Model")
        st.write("**Skenario 5** — Chi-square + SMOTE + LSTM")
        st.divider()
        st.subheader("Hasil Evaluasi (Data Test)")
        st.metric("F1-Score", f"{metrik['f1_score']:.4f}")
        st.metric("AUC", f"{metrik['auc']:.4f}")
        st.metric("Accuracy", f"{metrik['accuracy']:.4f}")
        st.metric("Recall", f"{metrik['recall']:.4f}")
        st.metric("Precision", f"{metrik['precision']:.4f}")
        st.caption(f"Threshold optimal: {threshold:.2f} · Fitur: {metrics['jumlah_fitur']}")

        with st.expander("Perbandingan 6 Skenario"):
            df = muat_perbandingan()
            if df is not None:
                kolom = ["Skenario", "Fitur", "Threshold", "Accuracy", "Precision",
                         "Recall", "F1-Score", "AUC"]
                st.dataframe(
                    df[kolom].style.format(precision=4),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.info("Jalankan rekap_hasil.py terlebih dahulu.")

        with st.expander("20 Fitur Terpilih"):
            for i, f in enumerate(artefak["selected_features"], 1):
                st.write(f"{i}. {f}")

    # ---------------- HEADER ----------------
    st.title("🏦 Prediksi Langganan Deposito Bank")
    st.write(
        "Aplikasi memprediksi apakah seorang nasabah kemungkinan akan berlangganan "
        "deposito berjangka (target **yes**). Model yang digunakan adalah **Skenario 5 "
        "(Chi-square + SMOTE + LSTM)** — model dengan F1-Score dan AUC tertinggi dari 6 skenario."
    )
    st.divider()

    # ---------------- FORM INPUT ----------------
    with st.form("form_prediksi"):
        st.subheader("Data Nasabah")

        st.markdown("**Data Numerik**")
        n1, n2 = st.columns(2)
        data = {}
        with n1:
            data["age"] = st.number_input(
                "Umur (age)", min_value=int(rentang["age"][0]),
                max_value=int(rentang["age"][1]),
                value=int(rentang["age"][2]), step=1)
            data["duration"] = st.number_input(
                "Durasi panggilan terakhir, detik (duration)", min_value=0,
                max_value=int(rentang["duration"][1]),
                value=int(rentang["duration"][2]), step=10)
            data["campaign"] = st.number_input(
                "Jumlah kontak dalam kampanye ini (campaign)", min_value=1,
                max_value=int(rentang["campaign"][1]),
                value=int(rentang["campaign"][2]), step=1)
            data["pdays"] = st.number_input(
                "Hari sejak kontak terakhir (pdays, 999 = belum pernah)", min_value=0,
                max_value=999, value=999, step=1)
            data["previous"] = st.number_input(
                "Jumlah kontak sebelumnya (previous)", min_value=0,
                max_value=int(rentang["previous"][1]),
                value=int(rentang["previous"][2]), step=1)
        with n2:
            data["emp.var.rate"] = st.number_input(
                "Tingkat variasi kerja (emp.var.rate)",
                min_value=rentang["emp.var.rate"][0],
                max_value=rentang["emp.var.rate"][1],
                value=round(rentang["emp.var.rate"][2], 2), step=0.1)
            data["cons.price.idx"] = st.number_input(
                "Indeks harga konsumen (cons.price.idx)",
                min_value=rentang["cons.price.idx"][0],
                max_value=rentang["cons.price.idx"][1],
                value=round(rentang["cons.price.idx"][2], 2), step=0.01)
            data["cons.conf.idx"] = st.number_input(
                "Indeks kepercayaan konsumen (cons.conf.idx)",
                min_value=rentang["cons.conf.idx"][0],
                max_value=rentang["cons.conf.idx"][1],
                value=round(rentang["cons.conf.idx"][2], 2), step=0.1)
            data["euribor3m"] = st.number_input(
                "Suku bunga Euribor 3 bulan (euribor3m)",
                min_value=rentang["euribor3m"][0],
                max_value=rentang["euribor3m"][1],
                value=round(rentang["euribor3m"][2], 3), step=0.01)
            data["nr.employed"] = st.number_input(
                "Jumlah karyawan kuartalan (nr.employed)",
                min_value=rentang["nr.employed"][0],
                max_value=rentang["nr.employed"][1],
                value=round(rentang["nr.employed"][2], 1), step=1.0)

        st.divider()
        st.markdown("**Data Kategorikal**")
        c1, c2 = st.columns(2)
        with c1:
            data["job"] = st.selectbox("Pekerjaan (job)", opsi["job"])
            data["marital"] = st.selectbox("Status pernikahan (marital)", opsi["marital"])
            data["education"] = st.selectbox("Pendidikan (education)", opsi["education"])
            data["default"] = st.selectbox("Kredit macet (default)", opsi["default"])
            data["housing"] = st.selectbox("KPR (housing)", opsi["housing"])
        with c2:
            data["loan"] = st.selectbox("Pinjaman pribadi (loan)", opsi["loan"])
            data["contact"] = st.selectbox("Tipe kontak (contact)", opsi["contact"])
            data["month"] = st.selectbox("Bulan kontak terakhir (month)", opsi["month"])
            data["day_of_week"] = st.selectbox("Hari kontak terakhir (day_of_week)", opsi["day_of_week"])
            data["poutcome"] = st.selectbox("Hasil kampanye sebelumnya (poutcome)", opsi["poutcome"])

        st.write("")
        tombol = st.form_submit_button("🔍 Prediksi", use_container_width=True, type="primary")

    # ---------------- HASIL PREDIKSI ----------------
    if tombol:
        X_input = preprocess_input(data, artefak)
        prob = float(model.predict(X_input, verbose=0).ravel()[0])
        pred = int(prob >= threshold)

        st.divider()
        st.subheader("Hasil Prediksi")
        r1, r2, r3 = st.columns(3)
        r1.metric("Probabilitas Langganan", f"{prob * 100:.2f}%")
        r2.metric("Threshold", f"{threshold:.2f}")
        r3.metric("Keputusan Model", "YES" if pred == 1 else "NO")

        st.progress(min(max(prob, 0.0), 1.0))

        if pred == 1:
            st.success(
                f"✅ Nasabah **diprediksi akan berlangganan deposito** "
                f"(probabilitas {prob * 100:.2f}% ≥ threshold {threshold * 100:.0f}%)."
            )
        else:
            st.warning(
                f"⚠️ Nasabah **diprediksi tidak berlangganan deposito** "
                f"(probabilitas {prob * 100:.2f}% < threshold {threshold * 100:.0f}%)."
            )

        st.caption(
            "Catatan: threshold dipilih dari data validasi agar keseimbangan "
            "precision dan recall optimal (data asli tidak seimbang)."
        )


if __name__ == "__main__":
    main()
