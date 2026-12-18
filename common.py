"""
common.py
Fungsi-fungsi yang dipakai bersama oleh semua skenario.
Dataset: bank-additional-full.csv (UCI Bank Marketing, 41.188 baris,
20 fitur input + 1 target "y", separator ";").

Isi file:
- load_data()          : cek missing value, imputasi, one-hot encoding
- split_and_scale()    : split 80:20 + MinMaxScaler
- build_lstm_model()   : arsitektur LSTM
- train_and_evaluate() : training, testing, hitung metrik, simpan hasil
"""

import json
import os
import random
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # backend tanpa GUI supaya bisa jalan dari terminal
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# ---------- Konfigurasi global ----------
SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "bank-additional-full.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Supaya log TensorFlow tidak terlalu ramai di terminal
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def set_seed(seed=SEED):
    """Set seed agar hasil training bisa diulang (reproducible)."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ============================================================
# 1. LOAD DATA + CEK MISSING VALUE + ONE-HOT ENCODING
# ============================================================
def load_data(path=DATA_PATH):
    """
    Tahap 'Cek Missing Value':
    - Baca bank-additional-full.csv (separator ';')
    - Nilai "unknown" dianggap missing value (diubah jadi NaN).
      Di dataset ini "unknown" ada di job, marital, education, default,
      housing, dan loan.
    - Isi missing value kategorikal dengan modus kolomnya
    - Target y diubah: yes = 1, no = 0
    - One-hot encoding untuk semua fitur kategorikal
    """
    df = pd.read_csv(path, sep=";")
    print(f"Jumlah baris & kolom awal : {df.shape}")

    # "unknown" bukan NaN asli, jadi kita ubah dulu supaya terdeteksi
    df = df.replace("unknown", np.nan)

    # Tampilkan kolom yang punya missing value
    jumlah_missing = df.isna().sum()
    print("\n[Cek Missing Value] jumlah NaN per kolom:")
    print(jumlah_missing[jumlah_missing > 0].to_string())

    # Imputasi: isi NaN dengan modus (nilai paling sering muncul)
    print("\n[Imputasi] missing value diisi dengan modus:")
    for col in df.columns[df.isna().any()]:
        modus = df[col].mode()[0]
        print(f"  - {col:10s} -> '{modus}'")
        df[col] = df[col].fillna(modus)

    # Pisahkan target dan fitur, lalu encode target jadi 0/1
    y = df["y"].map({"no": 0, "yes": 1}).astype(int)
    X = df.drop(columns=["y"])

    # One-hot encoding untuk kolom kategorikal (tipe object)
    kolom_kategori = X.select_dtypes(include="object").columns.tolist()
    X = pd.get_dummies(X, columns=kolom_kategori, dtype=int)

    print(f"\nJumlah fitur setelah one-hot : {X.shape[1]}")
    print("Distribusi target (0=no, 1=yes):", y.value_counts().to_dict())
    return X, y


# ============================================================
# 2. SPLIT 80:20 + MINMAXSCALER
# ============================================================
def split_and_scale(X, y, test_size=0.2, val_size=0.1):
    """
    - Split data: 80% training, 20% testing (stratified, random_state=42).
    - Dari 80% training, sisihkan 10% sebagai data validasi ASLI
      (tidak ikut di-resample) untuk memilih threshold prediksi.
    - MinMaxScaler di-fit di data latih saja, lalu transform val & test.
      Semua nilai jadi berada di rentang [0, 1].
    """
    X = X.values.astype("float32")
    y = y.values.astype("int32")

    # Split utama 80:20
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )

    # Sisihkan 10% dari data training untuk validasi pemilihan threshold
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_tr, y_tr, test_size=val_size, random_state=SEED, stratify=y_tr
    )

    # MinMaxScaler: fit hanya di data latih
    scaler = MinMaxScaler()
    X_fit = scaler.fit_transform(X_fit)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_te)

    print(f"\nUkuran data latih (fit) : {X_fit.shape}")
    print(f"Ukuran data validasi    : {X_val.shape}")
    print(f"Ukuran data test        : {X_test.shape}")

    return (
        X_fit.astype("float32"),
        X_val.astype("float32"),
        X_test.astype("float32"),
        y_fit,
        y_val,
        y_te,
        scaler,
    )


# ============================================================
# 3. ARSITEKTUR LSTM
# ============================================================
def build_lstm_model(n_fitur, lstm1=64, lstm2=32, dropout=0.2, lr=0.001):
    """
    Arsitektur LSTM sesuai Final_choice.md:
    LSTM(64) -> Dropout(0.2) -> LSTM(32) -> Dropout(0.2)
    -> Dense(16, relu) -> Dense(1, sigmoid)

    Bentuk input: (1, n_fitur) = 1 timestep, semua fitur jadi channel.
    Catatan: bentuk (n_fitur, 1) (tiap fitur 1 timestep) sudah dicoba, tapi
    model stuck menebak "no" semua (AUC ~0.67). Dengan (1, n_fitur) model
    belajar dengan baik (AUC ~0.88) dan training jauh lebih cepat.
    """
    model = Sequential(
        [
            Input(shape=(1, n_fitur)),
            LSTM(lstm1, return_sequences=True),
            Dropout(dropout),
            LSTM(lstm2),
            Dropout(dropout),
            Dense(16, activation="relu"),
            Dense(1, activation="sigmoid"),  # output probabilitas kelas 1 (yes)
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ============================================================
# 4. PILIH THRESHOLD & HITUNG METRIK
# ============================================================
def pilih_threshold(y_true, prob):
    """
    Cari threshold terbaik di data validasi (distribusi asli).
    Threshold dicoba dari 0.30 sampai 0.85.
    Kriteria: akurasi tertinggi; kalau sama, F1 tertinggi.
    """
    kandidat = np.arange(0.30, 0.86, 0.01)
    terbaik_t, terbaik_acc, terbaik_f1 = 0.5, -1.0, -1.0

    for t in kandidat:
        pred = (prob >= t).astype(int)
        acc = accuracy_score(y_true, pred)
        f1 = f1_score(y_true, pred, zero_division=0)
        if acc > terbaik_acc + 1e-12 or (
            abs(acc - terbaik_acc) <= 1e-12 and f1 > terbaik_f1
        ):
            terbaik_t, terbaik_acc, terbaik_f1 = round(float(t), 2), acc, f1

    return terbaik_t


def hitung_metrik(y_true, prob, threshold):
    """Hitung Accuracy, Precision, Recall, F1, dan AUC."""
    pred = (prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, prob)),
    }


def simpan_plot_roc(y_true, prob, auc, judul, path):
    """Simpan grafik kurva ROC."""
    fpr, tpr, _ = roc_curve(y_true, prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"ROC curve (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Acak (AUC = 0.5)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Kurva ROC - {judul}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def simpan_plot_history(history, judul, path):
    """Simpan grafik loss dan accuracy per epoch."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    ax[0].plot(history.history["loss"], label="Train Loss")
    ax[0].plot(history.history["val_loss"], label="Val Loss")
    ax[0].set_title("Loss per Epoch")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(history.history["accuracy"], label="Train Accuracy")
    ax[1].plot(history.history["val_accuracy"], label="Val Accuracy")
    ax[1].set_title("Accuracy per Epoch")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy")
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    fig.suptitle(judul)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# ============================================================
# 5. TRAINING + TESTING + EVALUASI
# ============================================================
def train_and_evaluate(
    nama,
    X_fit,
    y_fit,
    X_val,
    y_val,
    X_test,
    y_test,
    out_dir,
    epoch_maks=50,
    batch_size=256,
):
    """
    Melatih LSTM dan mengevaluasi di data test.

    Catatan:
    - Data yang masuk (X_fit, y_fit) sudah melalui preprocessing + seleksi
      fitur + penanganan imbalanced data sesuai skenario.
    - X_val, y_val adalah data validasi ASLI (tidak di-resample) untuk
      memilih threshold prediksi.
    - EarlyStopping memakai 10% data latih (yang sudah di-resample).
    - Waktu training = waktu model.fit(), waktu testing = waktu model.predict().
    """
    set_seed()
    os.makedirs(out_dir, exist_ok=True)

    # Ubah bentuk ke (jumlah_sampel, 1, jumlah_fitur) untuk LSTM
    # (1 timestep, semua fitur menjadi channel)
    n_fitur = X_fit.shape[1]
    X_fit_3d = X_fit.reshape(-1, 1, n_fitur)
    X_val_3d = X_val.reshape(-1, 1, n_fitur)
    X_test_3d = X_test.reshape(-1, 1, n_fitur)

    # Pisahkan 10% data latih untuk validasi EarlyStopping
    X_tr, X_es, y_tr, y_es = train_test_split(
        X_fit_3d, y_fit, test_size=0.1, random_state=SEED, stratify=y_fit
    )

    model = build_lstm_model(n_fitur)

    # EarlyStopping: berhenti kalau val_loss tidak membaik 5 epoch,
    # lalu kembalikan bobot terbaik
    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    # ---------- TRAINING ----------
    mulai = time.time()
    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_es, y_es),
        epochs=epoch_maks,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0,
    )
    waktu_training = time.time() - mulai

    # ---------- TESTING ----------
    mulai = time.time()
    prob_test = model.predict(X_test_3d, verbose=0).ravel()
    waktu_testing = time.time() - mulai

    # Pilih threshold di data validasi (bukan di data test!)
    prob_val = model.predict(X_val_3d, verbose=0).ravel()
    threshold = pilih_threshold(y_val, prob_val)

    # Hitung metrik di data test
    metrik = hitung_metrik(y_test, prob_test, threshold)
    metrik_05 = hitung_metrik(y_test, prob_test, 0.5)

    # ---------- TAMPILKAN HASIL ----------
    pred_test = (prob_test >= threshold).astype(int)
    epochs_terpakai = len(history.history["loss"])

    print("\n" + "=" * 60)
    print(f"HASIL {nama.upper()}")
    print("=" * 60)
    print(f"Jumlah fitur        : {n_fitur}")
    print(f"Epoch dijalankan    : {epochs_terpakai} (maksimal {epoch_maks})")
    print(f"Threshold terpilih  : {threshold:.2f} (dari data validasi)")
    print(f"Accuracy            : {metrik['accuracy']:.4f}")
    print(f"Precision           : {metrik['precision']:.4f}")
    print(f"Recall              : {metrik['recall']:.4f}")
    print(f"F1-score            : {metrik['f1_score']:.4f}")
    print(f"AUC                 : {metrik['auc']:.4f}")
    print(f"Waktu training      : {waktu_training:.2f} detik")
    print(f"Waktu testing       : {waktu_testing:.4f} detik")
    print(f"(Info: akurasi di threshold 0.50 = {metrik_05['accuracy']:.4f})")
    print("\nClassification Report (threshold terpilih):")
    print(
        classification_report(
            y_test,
            pred_test,
            target_names=["no (0)", "yes (1)"],
            digits=4,
            zero_division=0,
        )
    )
    print("Confusion Matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_test, pred_test))

    # ---------- SIMPAN HASIL ----------
    simpan_plot_roc(
        y_test, prob_test, metrik["auc"], nama, os.path.join(out_dir, "roc.png")
    )
    simpan_plot_history(history, nama, os.path.join(out_dir, "history.png"))
    model.save(os.path.join(out_dir, "model.h5"))

    hasil = {
        "skenario": nama,
        "jumlah_fitur": int(n_fitur),
        "epochs_dijalankan": int(epochs_terpakai),
        "threshold": threshold,
        "metrik": metrik,
        "metrik_threshold_0_5": metrik_05,
        "waktu_training_detik": round(waktu_training, 3),
        "waktu_testing_detik": round(waktu_testing, 4),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(hasil, f, indent=2)

    print(f"\nHasil disimpan di folder: {out_dir}")
    return hasil
