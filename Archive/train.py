"""train.py - latih dan evaluasi model prediksi emisi CO2 kendaraan.

Jalankan dari folder proyek:  python train.py
"""
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "CO2 Emissions(g/km)"
KATEGORI = ["Vehicle Class", "Transmission", "Fuel Type"]
ANGKA_B = ["Engine Size(L)", "Cylinders"]                         # Skenario B: spesifikasi saja
ANGKA_A = ANGKA_B + ["Fuel Consumption Comb (L/100 km)"]          # Skenario A: + konsumsi BBM

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------------------------------------------------------- 1. Baca dan bersihkan data
df = pd.read_csv("data/CO2_Emissions_Canada.csv")
print("Data awal                     :", len(df), "baris")

df = df.dropna().drop_duplicates()
print("Setelah hapus kosong/duplikat :", len(df), "baris")

df = df[(df[ANGKA_A + [TARGET]] > 0).all(axis=1)]
print("Setelah hapus nilai tidak valid:", len(df), "baris")

q1, q3 = df[TARGET].quantile([0.25, 0.75])
iqr = q3 - q1
df = df[df[TARGET].between(q1 - 3 * iqr, q3 + 3 * iqr)]
print("Setelah hapus outlier (IQR x 3):", len(df), "baris")

# Grafik eksplorasi sederhana: sebaran emisi
plt.figure(figsize=(6, 4))
plt.hist(df[TARGET], bins=40)
plt.title("Distribusi emisi CO2")
plt.xlabel("CO2 (g/km)")
plt.ylabel("Jumlah kendaraan")
plt.tight_layout()
plt.savefig("outputs/distribusi_emisi.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- 2. Bagi data latih 80% dan uji 20%
train, test = train_test_split(df, test_size=0.2, random_state=SEED)
y_train, y_test = train[TARGET], test[TARGET]
print("\nData latih:", len(train), "| data uji:", len(test))


# ---------------------------------------------------------------- 3. Model yang dibandingkan
def buat_pipeline(model, kolom_angka):
    """Pra-pemrosesan ada di dalam Pipeline supaya data uji tidak 'bocor' ke proses latih."""
    prep = ColumnTransformer([
        ("angka", StandardScaler(), kolom_angka),
        ("kategori", OneHotEncoder(handle_unknown="ignore"), KATEGORI),
    ])
    return Pipeline([("prep", prep), ("model", model)])


# nama: (model, grid hyperparameter yang dicoba)
KANDIDAT = {
    "Baseline rata-rata": (DummyRegressor(), {}),
    "Linear Regression": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10]}),
    "Random Forest": (RandomForestRegressor(random_state=SEED),
                      {"model__n_estimators": [100, 200], "model__max_depth": [10, None]}),
    "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),
                          {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1],
                           "model__max_depth": [3, 4]}),
}


def ukur(y_asli, y_prediksi):
    return {
        "R2": r2_score(y_asli, y_prediksi),
        "MAE": mean_absolute_error(y_asli, y_prediksi),
        "RMSE": mean_squared_error(y_asli, y_prediksi) ** 0.5,
        "MAPE": mean_absolute_percentage_error(y_asli, y_prediksi) * 100,
    }


def kategori_rubrik(skor):
    if skor >= 85:
        return "Excellent"
    if skor >= 75:
        return "Good"
    if skor >= 65:
        return "Average"
    return "Poor"


# ---------------------------------------------------------------- 4. Latih dan evaluasi (Skenario A dan B)
kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
hasil = []
model_terlatih = {}

for skenario, kolom_angka in [("A", ANGKA_A), ("B", ANGKA_B)]:
    fitur = KATEGORI + kolom_angka
    for nama, (model, grid) in KANDIDAT.items():
        # grid search dengan 5-fold cross-validation pada data latih
        cari = GridSearchCV(buat_pipeline(model, kolom_angka), grid, cv=kfold,
                            scoring="neg_root_mean_squared_error")
        cari.fit(train[fitur], y_train)
        terbaik = cari.best_estimator_

        r2_cv = cross_val_score(terbaik, train[fitur], y_train, cv=kfold, scoring="r2")
        m = ukur(y_test, terbaik.predict(test[fitur]))          # data uji dipakai satu kali
        skor = min(100 - m["MAPE"], m["R2"] * 100)              # akurasi = 100 - MAPE, dibatasi oleh R2

        hasil.append({
            "Skenario": skenario, "Model": nama,
            "R2_CV_rata2": r2_cv.mean(), "R2_CV_std": r2_cv.std(),
            "RMSE_CV": -cari.best_score_,
            "R2_uji": m["R2"], "MAE_uji": m["MAE"], "RMSE_uji": m["RMSE"], "MAPE_uji": m["MAPE"],
            "Akurasi_persen": 100 - m["MAPE"], "Kategori_rubrik": kategori_rubrik(skor),
        })
        model_terlatih[(skenario, nama)] = terbaik
        print(f"[{skenario}] {nama:<20} R2 uji = {m['R2']:.4f} | MAPE = {m['MAPE']:.2f}%")

hasil = pd.DataFrame(hasil)
hasil.to_csv("outputs/hasil_perbandingan_model.csv", index=False)
print("\n=== Hasil perbandingan model ===")
print(hasil.round(4).to_string(index=False))

# ---------------------------------------------------------------- 5. Pilih model terbaik Skenario B
kandidat_b = hasil[(hasil["Skenario"] == "B") & (hasil["Model"] != "Baseline rata-rata")]
nama_terbaik = kandidat_b.loc[kandidat_b["RMSE_CV"].idxmin(), "Model"]
model_b = model_terlatih[("B", nama_terbaik)]
fitur_b = KATEGORI + ANGKA_B
print("\nModel terbaik Skenario B:", nama_terbaik)

prediksi = model_b.predict(test[fitur_b])
metrik = ukur(y_test, prediksi)
print({k: round(v, 4) for k, v in metrik.items()})

plt.figure(figsize=(5.5, 5.5))
plt.scatter(y_test, prediksi, s=8, alpha=0.5)
batas = [y_test.min(), y_test.max()]
plt.plot(batas, batas, "k--")
plt.title(f"Prediksi vs aktual ({nama_terbaik}, Skenario B)")
plt.xlabel("Aktual (g/km)")
plt.ylabel("Prediksi (g/km)")
plt.tight_layout()
plt.savefig("outputs/prediksi_vs_aktual.png", dpi=150)
plt.close()


# ---------------------------------------------------------------- 6. Galat per kelompok (analisis bias)
def galat_per_kelompok(kolom):
    d = pd.DataFrame({"grup": test[kolom].values, "galat": prediksi - y_test.values})
    d["galat_abs"] = d["galat"].abs()
    tabel = d.groupby("grup").agg(n=("galat", "size"), MAE=("galat_abs", "mean"), ME=("galat", "mean"))
    tabel["D_g"] = tabel["MAE"] / metrik["MAE"]          # galat kelompok dibanding galat total
    tabel["ditandai"] = tabel["D_g"] > 1.5               # galat lebih dari 1,5x rata-rata
    tabel["sampel_kecil"] = tabel["n"] < 30              # sampel uji terlalu sedikit
    return tabel.sort_values("D_g", ascending=False)


galat_bbm = galat_per_kelompok("Fuel Type")
galat_kelas = galat_per_kelompok("Vehicle Class")
galat_bbm.to_csv("outputs/galat_per_bahan_bakar.csv")
galat_kelas.to_csv("outputs/galat_per_kelas_kendaraan.csv")
print("\n=== Galat per jenis bahan bakar ===")
print(galat_bbm.round(3))
print("\n=== Galat per kelas kendaraan ===")
print(galat_kelas.round(3))

# ---------------------------------------------------------------- 7. Simpan model dan info untuk aplikasi
info = {
    "nama_model": nama_terbaik,
    "kategori": {k: sorted(train[k].unique().tolist()) for k in KATEGORI},
    "mesin_min": float(train["Engine Size(L)"].min()),
    "mesin_max": float(train["Engine Size(L)"].max()),
    "silinder": sorted(int(c) for c in train["Cylinders"].unique()),
    "metrik_uji": metrik,
    "n_latih": len(train),
    "n_uji": len(test),
    "bbm_kurang_andal": galat_bbm[galat_bbm["ditandai"] | galat_bbm["sampel_kecil"]].index.tolist(),
    "kelas_kurang_andal": galat_kelas[galat_kelas["ditandai"] | galat_kelas["sampel_kecil"]].index.tolist(),
}
joblib.dump(model_b, "models/model.joblib")
joblib.dump(info, "models/info.joblib")
print("\nSelesai. Model disimpan di folder models/, tabel dan grafik di folder outputs/.")
