"""
rekap_hasil.py
Membaca metrics.json dari 6 skenario lalu membuat tabel perbandingan.
Jalankan setelah semua skenario selesai: python rekap_hasil.py
"""

import json
import os

import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FOLDER = ["skenario1", "skenario2", "skenario3", "skenario4", "skenario5", "skenario6"]

baris = []
for folder in FOLDER:
    path = os.path.join(OUTPUT_DIR, folder, "metrics.json")
    if not os.path.exists(path):
        print(f"Lewati {folder}: metrics.json belum ada")
        continue
    with open(path) as f:
        h = json.load(f)
    m = h["metrik"]
    baris.append(
        {
            "Skenario": h["skenario"],
            "Fitur": h["jumlah_fitur"],
            "Epoch": h["epochs_dijalankan"],
            "Threshold": h["threshold"],
            "Accuracy": round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1-Score": round(m["f1_score"], 4),
            "AUC": round(m["auc"], 4),
            "Train (s)": h["waktu_training_detik"],
            "Test (s)": h["waktu_testing_detik"],
        }
    )

tabel = pd.DataFrame(baris)
print(tabel.to_string(index=False))

# Simpan ke CSV
tabel.to_csv(os.path.join(OUTPUT_DIR, "rekap_hasil.csv"), index=False)

# Simpan ke Markdown (tanpa library tambahan)
kolom = tabel.columns.tolist()
with open(os.path.join(OUTPUT_DIR, "rekap_hasil.md"), "w") as f:
    f.write("| " + " | ".join(kolom) + " |\n")
    f.write("|" + "|".join(["---"] * len(kolom)) + "|\n")
    for _, row in tabel.iterrows():
        f.write("| " + " | ".join(str(v) for v in row.tolist()) + " |\n")

print(f"\nTabel disimpan di: {os.path.join(OUTPUT_DIR, 'rekap_hasil.csv')}")
