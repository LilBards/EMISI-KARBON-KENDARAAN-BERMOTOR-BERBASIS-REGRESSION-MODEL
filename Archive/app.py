"""app.py - aplikasi MVP: estimasi emisi CO2 dan jejak karbon tahunan kendaraan.

Jalankan (setelah python train.py):  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

NAMA_BBM = {"X": "Bensin reguler", "Z": "Bensin premium", "D": "Diesel",
            "E": "Etanol (E85)", "N": "Gas alam"}

st.title("Estimasi Emisi CO2 Kendaraan")
st.caption("Proyek AI (COMP6468031) - SDG 13: Climate Action")

try:
    model = joblib.load("models/model.joblib")
    info = joblib.load("models/info.joblib")
except FileNotFoundError:
    st.error("Model belum ada. Jalankan `python train.py` dulu, lalu muat ulang halaman ini.")
    st.stop()

# ---- Input pengguna
kelas = st.selectbox("Kelas kendaraan", info["kategori"]["Vehicle Class"])
transmisi = st.selectbox("Transmisi", info["kategori"]["Transmission"])
bbm = st.selectbox("Jenis bahan bakar", info["kategori"]["Fuel Type"],
                   format_func=lambda k: f"{k} - {NAMA_BBM.get(k, k)}")
mesin = st.slider("Ukuran mesin (liter)", info["mesin_min"], info["mesin_max"], 2.0, 0.1)
silinder = st.selectbox("Jumlah silinder", info["silinder"])
jarak = st.number_input("Jarak tempuh per tahun (km)", min_value=1, max_value=200000,
                        value=12000, step=500)

# ---- Hitung
if st.button("Hitung emisi"):
    data = pd.DataFrame([{
        "Vehicle Class": kelas, "Transmission": transmisi, "Fuel Type": bbm,
        "Engine Size(L)": mesin, "Cylinders": silinder,
    }])
    prediksi = max(model.predict(data)[0], 0)
    jejak = prediksi * jarak / 1000                  # kg CO2 per tahun
    rmse = info["metrik_uji"]["RMSE"]

    st.metric("Emisi prediksi", f"{prediksi:.0f} g/km")
    st.metric("Jejak karbon tahunan", f"{jejak:,.0f} kg CO2/tahun")
    st.write(f"Perkiraan rentang emisi: {max(prediksi - rmse, 0):.0f} - {prediksi + rmse:.0f} g/km")

    # peringatan untuk kategori yang kurang andal (hasil analisis bias di train.py)
    if bbm in info["bbm_kurang_andal"]:
        st.warning("Jenis bahan bakar ini sampelnya sedikit atau galat modelnya tinggi, "
                   "jadi prediksinya kurang andal.")
    if kelas in info["kelas_kurang_andal"]:
        st.warning("Kelas kendaraan ini sampelnya sedikit atau galat modelnya tinggi, "
                   "jadi prediksinya kurang andal.")

st.info("Hasil ini adalah estimasi statistik, bukan pengukuran resmi. Model dilatih dari data kendaraan "
        "ringan di Kanada (emisi knalpot), jadi tidak mewakili kendaraan di Indonesia, sepeda motor, "
        "atau kendaraan listrik, dan tidak boleh dijadikan satu-satunya dasar keputusan pajak, denda, "
        "atau klaim lingkungan.")

with st.expander("Tentang model"):
    m = info["metrik_uji"]
    st.write(f"Model: {info['nama_model']} (hanya memakai spesifikasi kendaraan). "
             f"Data latih {info['n_latih']:,}, data uji {info['n_uji']:,}.")
    st.write(f"Pada data uji: R2 = {m['R2']:.3f}, MAE = {m['MAE']:.1f} g/km, "
             f"RMSE = {m['RMSE']:.1f} g/km, MAPE = {m['MAPE']:.1f}%.")
    st.write("Sumber data: Natural Resources Canada, Fuel Consumption Ratings "
             "(Open Government Licence - Canada).")
