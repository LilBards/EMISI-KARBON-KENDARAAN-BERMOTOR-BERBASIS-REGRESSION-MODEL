# EMISI-KARBON-KENDARAAN-BERMOTOR-BERBASIS-REGRESSION-MODEL
MANUAL PENGGUNA
Estimasi Emisi CO2 Kendaraan Bermotor (Proyek Artificial Intelligence COMP6468031)
SDG 13: Climate Action
Kelompok: Kent Nicholas Tanuwidjaja - 2902567272    Kelas: LB75    Dosen: Selvi Lukman
          Ken Ikiru Inochi - 2902648313
          Rafael Alonso Tenggana - 2902587822

1. TENTANG APLIKASI
Aplikasi ini memperkirakan emisi CO2 kendaraan (gram per km) dari spesifikasi
teknisnya, lalu menghitung jejak karbon tahunan (kg CO2 per tahun) dari jarak
tempuh yang diisi pengguna. Model dilatih dari data peringkat konsumsi bahan
bakar kendaraan ringan Pemerintah Kanada (dataset CO2 Emissions Canada).
Hasilnya adalah estimasi statistik, bukan pengukuran resmi.

2. ISI FOLDER
  train.py            Program pelatihan dan evaluasi model
  app.py              Aplikasi web (Streamlit)
  requirements.txt    Daftar library Python
  data/CO2_Emissions_Canada.csv   Dataset
Folder models/ dan outputs/ dibuat otomatis oleh train.py.

3. KEBUTUHAN
- Python 3.10 atau lebih baru (python.org)
- Koneksi internet hanya untuk memasang library
- Sistem: Windows, macOS, atau Linux

4. INSTALASI (sekali saja)
Buka terminal di dalam folder proyek.
  macOS/Linux:
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
  Windows:
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
Tanda (.venv) di awal baris terminal berarti lingkungan sudah diaktif.



6. MELATIH MODEL
Jalankan:
    python train.py
Proses memakan sekitar 3 sampai 15 menit dan terminal terlihat diam beberapa
saat; itu normal. Setelah muncul tulisan "Selesai", terbentuk:
  models/   model terlatih dan informasi kategori
  outputs/  tabel hasil (CSV) dan grafik (PNG)

7. MENJALANKAN APLIKASI
Pada terminal yang sama (lingkungan virtual aktif), jalankan:
    python -m streamlit run app.py
Browser akan terbuka di http://localhost:8501. Jika diminta email, tekan Enter.
Untuk berhenti, tekan Ctrl+C di terminal.

8. CARA MEMAKAI APLIKASI
  1. Pilih Kelas kendaraan, Transmisi, dan Jenis bahan bakar.
     (Kode bahan bakar: X = bensin reguler, Z = bensin premium, D = diesel,
      E = etanol E85)
  2. Atur Ukuran mesin (liter) dan pilih Jumlah silinder.
  3. Isi Jarak tempuh per tahun (km).
  4. Klik "Hitung emisi".
  [Tangkapan layar halaman utama]
  [Tangkapan layar hasil perhitungan]

8. MEMBACA HASIL
- Emisi prediksi (g/km): perkiraan emisi CO2 per kilometer.
- Perkiraan rentang: prediksi plus-minus RMSE pada data uji.
- Jejak karbon tahunan (kg CO2/tahun) = emisi (g/km) x jarak (km) / 1000.
  Contoh: 200 g/km x 12.000 km / 1000 = 2.400 kg CO2 per tahun.
- Peringatan kuning muncul jika kategori yang dipilih memiliki sedikit sampel
  atau galat model yang tinggi, sehingga prediksinya kurang andal.

9. MASALAH UMUM
- "Model belum ada": jalankan python train.py sampai selesai, dari folder yang
  sama dengan app.py.
- FileNotFoundError saat train.py: terminal belum di folder proyek, atau berkas
  data/CO2_Emissions_Canada.csv tidak ada.
- "command not found: python" (macOS): aktifkan lingkungan virtual, atau pakai python3.
- Error TypeError saat membuka model: train.py dan streamlit dijalankan dengan
  Python berbeda. Aktifkan .venv, jalankan ulang train.py, lalu pakai
  python -m streamlit run app.py.
- Layar kosong di browser: muat ulang keras (Cmd/Ctrl+Shift+R), coba browser
  lain, atau jalankan pip install --upgrade streamlit.

10. KETERBATASAN
- Data kendaraan ringan Kanada dan hanya emisi knalpot; tidak mewakili seluruh
  kendaraan Indonesia, sepeda motor, atau kendaraan listrik.
- Kode jenis bahan bakar pada dataset berbeda dari jenis BBM di Indonesia.
- Hasil bukan dasar tunggal untuk keputusan pajak, denda, atau klaim lingkungan.

11. SUMBER DATA
Natural Resources Canada, Fuel Consumption Ratings (Open Government Licence -
Canada), melalui dataset CO2 Emissions Canada. [URL dan tanggal akses]
