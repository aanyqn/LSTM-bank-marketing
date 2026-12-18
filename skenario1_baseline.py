"""
SKENARIO 1 - BASELINE
Alur: Cek Missing Value -> MinMaxScaler -> LSTM -> Evaluasi
Jalankan: python skenario1_baseline.py
"""

import os
from common import (set_seed, load_data, split_and_scale,
                    train_and_evaluate, OUTPUT_DIR)

set_seed()

# 1. Load data + cek missing value + imputasi + one-hot encoding
X, y = load_data()

# 2. Split 80:20 (stratified) + MinMaxScaler
X_fit, X_val, X_test, y_fit, y_val, y_test, scaler = split_and_scale(X, y)

# 3. LSTM + evaluasi
hasil = train_and_evaluate(
    nama="Skenario 1 - Baseline",
    X_fit=X_fit, y_fit=y_fit,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test,
    out_dir=os.path.join(OUTPUT_DIR, "skenario1"),
)
