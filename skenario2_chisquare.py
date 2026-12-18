"""
SKENARIO 2 - SELEKSI FITUR (CHI-SQUARE)
Alur: Cek Missing Value -> MinMaxScaler -> Chi-square -> LSTM -> Evaluasi
Jalankan: python skenario2_chisquare.py
"""

import os
from sklearn.feature_selection import SelectKBest, chi2
from common import (set_seed, load_data, split_and_scale,
                    train_and_evaluate, OUTPUT_DIR)

set_seed()

# 1. Load data + cek missing value + imputasi + one-hot encoding
X, y = load_data()

# 2. Split 80:20 (stratified) + MinMaxScaler
X_fit, X_val, X_test, y_fit, y_val, y_test, scaler = split_and_scale(X, y)

# 3. Seleksi fitur Chi-square: ambil 20 fitur terbaik
#    Syarat Chi-square: nilai fitur >= 0, sudah dipenuhi MinMaxScaler [0, 1]
selector = SelectKBest(score_func=chi2, k=20)
X_fit = selector.fit_transform(X_fit, y_fit)   # fit hanya di data latih
X_val = selector.transform(X_val)
X_test = selector.transform(X_test)

# Tampilkan fitur yang lolos seleksi
fitur_terpilih = X.columns[selector.get_support()].tolist()
print("\n20 fitur terpilih (Chi-square):")
for i, fitur in enumerate(fitur_terpilih, 1):
    print(f"  {i:2d}. {fitur}")

# 4. LSTM + evaluasi
hasil = train_and_evaluate(
    nama="Skenario 2 - Chi-square + LSTM",
    X_fit=X_fit, y_fit=y_fit,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test,
    out_dir=os.path.join(OUTPUT_DIR, "skenario2"),
)
