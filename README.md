# Klasifikasi Pola Pengeluaran Bulanan Mahasiswa Perantau Kendari Menggunakan Ridge Classifier dan KNN dengan Certainty Factor untuk Rekomendasi Alokasi Anggaran

Repositori ini berisi kode sumber, alur pelatihan dan evaluasi model *machine learning*, mesin inferensi *Forward Chaining + Certainty Factor*, serta aplikasi web interaktif untuk proyek akhir mata kuliah **Kecerdasan Buatan (EEA63032)** di Universitas Halu Oleo.

## Tautan Aplikasi
- **Aplikasi Streamlit (Live):** [https://klasifikasi-pengeluaran-mahasiswa-kendari-7nzaoyh46ifktsvoszjf.streamlit.app](https://klasifikasi-pengeluaran-mahasiswa-kendari-7nzaoyh46ifktsvoszjf.streamlit.app)
- **Repositori GitHub:** [https://github.com/SYAHRIL65/klasifikasi-pengeluaran-mahasiswa-kendari](https://github.com/SYAHRIL65/klasifikasi-pengeluaran-mahasiswa-kendari)

## Deskripsi Proyek
Mahasiswa perantau di Kota Kendari menghadapi dinamika biaya hidup bulanan yang bervariasi, mulai dari biaya tempat tinggal/kost, makan harian, mobilitas/transportasi, kebutuhan kuota/pulsa untuk kuliah, hingga pengeluaran hiburan/impulsif. Sistem ini menggabungkan dua algoritma *machine learning* (**Ridge Classifier** dan **K-Nearest Neighbors / KNN**) dengan komponen AI klasik (**Forward Chaining + Certainty Factor**, 9 aturan `IF-THEN`) untuk mengklasifikasikan pola pengeluaran bulanan (*Hemat / Terkendali*, *Seimbang / Moderat*, atau *Boros / Defisit*) dan memberikan rekomendasi alokasi anggaran beserta tingkat keyakinan (*Certainty Factor*).

## Fitur Utama Sistem
- **Pemisahan Eksplisit Pengeluaran Transportasi & Kuota/Pulsa:**
  - `pengeluaran_transportasi` dan `rasio_transportasi` dipisahkan dari `pengeluaran_kuota_pulsa` dan `rasio_kuota_pulsa` agar pola mobilitas harian di Kendari dan kebutuhan koneksi/kuota kuliah dapat dianalisis serta direkomendasikan secara spesifik.
- **Perbandingan Dua Model Machine Learning:**
  - Membandingkan **Ridge Classifier** dan **KNN** menggunakan *train/test split*, *stratified cross-validation*, *confusion matrix*, *precision*, *recall*, dan *F1-score*.
- **Mesin Inferensi Forward Chaining + Certainty Factor:**
  - Menggabungkan hasil prediksi kedua model bersama rasio pengeluaran dan status dana darurat melalui aturan `IF-THEN` (`R1`–`R9`) serta mendukung penyesuaian bobot `CF` secara langsung pada antarmuka aplikasi.
- **Aplikasi Web Interaktif (Streamlit):**
  - Menyediakan simulasi input pengeluaran bulanan, ringkasan evaluasi model, dan panel pengaturan parameter `Certainty Factor`.

## Struktur Berkas
- `pipeline_ml_cf.py` : Pembuatan/pemuatan dataset, rekayasa fitur rasio, pelatihan & evaluasi Ridge Classifier vs. KNN, serta mesin *Forward Chaining + Certainty Factor*.
- `app.py` : Antarmuka aplikasi web berbasis Streamlit.
- `requirements.txt` : Daftar dependensi Python untuk menjalankan aplikasi secara lokal maupun di Streamlit Community Cloud.
- `.gitignore` : Daftar berkas dan direktori yang diabaikan oleh Git.

## Etika & Privasi Data
Data survei dikumpulkan secara anonim tanpa mencantumkan identitas pribadi (nama, NIM, nomor kontak, atau alamat spesifik) sesuai prinsip **UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi**, dan rekomendasi sistem bersifat pendukung perencanaan anggaran (bukan nasihat keuangan profesional), sejalan dengan **SDG 1**, **SDG 4**, dan **SDG 12**.
