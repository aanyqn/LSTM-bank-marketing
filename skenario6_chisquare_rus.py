"""
SKENARIO 6 - SELEKSI FITUR + IMBALANCED DATA 2 (CHI-SQUARE + RUS)
Alur: Cek Missing Value -> MinMaxScaler -> Chi-square -> RUS -> LSTM -> Evaluasi
Jalankan: python skenario6_chisquare_rus.py
"""

import os

import numpy as np
from common import (
    OUTPUT_DIR,
    SEED,
    load_data,
    set_seed,
    split_and_scale,
    train_and_evaluate,
)
from imblearn.under_sampling import RandomUnderSampler
from sklearn.feature_selection import SelectKBest, chi2

set_seed()

# 1. Load data + cek missing value + imputasi + one-hot encoding
X, y = load_data()

# 2. Split 80:20 (stratified) + MinMaxScaler
X_fit, X_val, X_test, y_fit, y_val, y_test, scaler = split_and_scale(X, y)

# 3. Seleksi fitur Chi-square: ambil 20 fitur terbaik
selector = SelectKBest(score_func=chi2, k=20)
X_fit = selector.fit_transform(X_fit, y_fit)  # fit hanya di data latih
X_val = selector.transform(X_val)
X_test = selector.transform(X_test)
print("\nJumlah fitur setelah Chi-square:", X_fit.shape[1])

# 4. RUS: kurangi sampel kelas mayoritas secara acak (hanya data latih)
print("Distribusi kelas data latih sebelum RUS:", np.bincount(y_fit))
rus = RandomUnderSampler(random_state=SEED)
X_fit, y_fit = rus.fit_resample(X_fit, y_fit)
print("Distribusi kelas data latih setelah RUS:", np.bincount(y_fit))

# 5. LSTM + evaluasi
hasil = train_and_evaluate(
    nama="Skenario 6 - Chi-square + RUS + LSTM",
    X_fit=X_fit,
    y_fit=y_fit,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    out_dir=os.path.join(OUTPUT_DIR, "skenario6"),
)
