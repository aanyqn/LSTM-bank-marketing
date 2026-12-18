"""
export_skenario5_artifacts.py
Mengekspor artefak preprocessing Skenario 5 (Chi-square + SMOTE + LSTM)
supaya model.h5 bisa dipakai di Streamlit tanpa training ulang.

Yang disimpan ke outputs/skenario5/preprocess.joblib:
- scaler (MinMaxScaler)
- feature_columns (urutan kolom setelah one-hot encoding)
- modes (nilai modus untuk imputasi "unknown")
- selected_features (20 fitur terpilih Chi-square)
- threshold (dari metrics.json)
Jalankan: python export_skenario5_artifacts.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2

from common import (set_seed, load_data, split_and_scale,
                    OUTPUT_DIR, DATA_PATH, SEED)

set_seed()

# 1. Ambil modus imputasi persis seperti di load_data()
raw = pd.read_csv(DATA_PATH, sep=";").replace("unknown", np.nan)
modes = {}
for col in raw.columns[raw.isna().any()]:
    modes[col] = str(raw[col].mode()[0])

# 2. Jalankan pipeline deterministik (seed sama) sampai data latih
X, y = load_data()
X_fit, X_val, X_test, y_fit, y_val, y_test, scaler = split_and_scale(X, y)
feature_columns = X.columns.tolist()

# 3. Fit Chi-square k=20 di data latih (sama dengan skenario5)
selector = SelectKBest(score_func=chi2, k=20)
selector.fit(X_fit, y_fit)
selected_features = [f for f, ok in zip(feature_columns, selector.get_support()) if ok]

# 4. Threshold dari metrics.json hasil training yang tersimpan
out_dir = os.path.join(OUTPUT_DIR, "skenario5")
with open(os.path.join(out_dir, "metrics.json")) as f:
    threshold = json.load(f)["threshold"]

artefak = {
    "scaler": scaler,
    "feature_columns": feature_columns,
    "modes": modes,
    "selected_features": selected_features,
    "threshold": threshold,
    "categorical_columns": [
        "job", "marital", "education", "default", "housing", "loan",
        "contact", "month", "day_of_week", "poutcome",
    ],
    "seed": SEED,
}
joblib.dump(artefak, os.path.join(out_dir, "preprocess.joblib"))

print("\nArtefak tersimpan:", os.path.join(out_dir, "preprocess.joblib"))
print("Jumlah feature_columns :", len(feature_columns))
print("Fitur terpilih (20)    :", selected_features)
print("Threshold              :", threshold)
