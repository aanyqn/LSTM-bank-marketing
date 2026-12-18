"""
SKENARIO 3 - IMBALANCED DATA 1 (SMOTE)
Alur: Cek Missing Value -> MinMaxScaler -> SMOTE -> LSTM -> Evaluasi
Jalankan: python skenario3_smote.py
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
from imblearn.over_sampling import SMOTE

set_seed()

# 1. Load data + cek missing value + imputasi + one-hot encoding
X, y = load_data()

# 2. Split 80:20 (stratified) + MinMaxScaler
X_fit, X_val, X_test, y_fit, y_val, y_test, scaler = split_and_scale(X, y)

# 3. SMOTE: buat sampel sintetis kelas minoritas (yes) supaya seimbang.
#    PENTING: hanya diterapkan ke data latih. Data validasi & test tetap asli.
print("\nDistribusi kelas data latih sebelum SMOTE:", np.bincount(y_fit))
smote = SMOTE(random_state=SEED)
X_fit, y_fit = smote.fit_resample(X_fit, y_fit)
print("Distribusi kelas data latih setelah SMOTE:", np.bincount(y_fit))

# 4. LSTM + evaluasi
hasil = train_and_evaluate(
    nama="Skenario 3 - SMOTE + LSTM",
    X_fit=X_fit,
    y_fit=y_fit,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    out_dir=os.path.join(OUTPUT_DIR, "skenario3"),
)
