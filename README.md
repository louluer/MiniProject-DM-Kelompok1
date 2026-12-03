Prediksi Lokasi Subseluler Protein *Saccharomyces cerevisiae* (`CYT` vs `NUC`)

Aplikasi klasifikasi biner berbasis **Streamlit** untuk memprediksi lokasi subseluler protein ragi (*Saccharomyces cerevisiae*) pada kompartemen **Cytosol (`CYT`)** dan **Nucleus (`NUC`)** menggunakan perbandingan algoritma **K-Nearest Neighbors (KNN)** dan **Random Forest**.

Proyek ini disusun untuk memenuhi tugas **Mini Project Mata Kuliah Data Mining** — Program Studi S1 Bioinformatika.

---

Anggota Kelompok & Pembagian Peran
* **Kelompok:** `<Nomor Kelompok>`
* **Anggota:**
  1. `<Nama Anggota 1>` (`<NIM>`) — `<Peran, mis. Analisis Data & Praproses>`
  2. `<Nama Anggota 2>` (`<NIM>`) — `<Peran, mis. Pemodelan & Evaluasi>`
  3. `<Nama Anggota 3>` (`<NIM>`) — `<Peran, mis. Pengembang Aplikasi Streamlit>`
  4. `<Nama Anggota 4>` (`<NIM>`) — `<Peran, mis. Penyusun Laporan & Dokumentasi>`

---

## Sumber Data
* **Dataset:** UCI Machine Learning Repository — *Yeast* (`id=110`)
* **Tautan:** https://archive.ics.uci.edu/dataset/110/yeast
* **Cakupan Proyek:** Subset klasifikasi biner untuk dua lokasi subseluler utama, yaitu `CYT` (Cytosol) dan `NUC` (Nucleus), dengan 8 fitur numerik hasil ekstraksi sekuens protein (`mcg`, `gvh`, `alm`, `mit`, `erl`, `pox`, `vac`, `nuc`).

---

## Struktur Repositori
```text
├── README.md
├── requirements.txt
├── app.py
├── notebooks/
│   └── Yeast_Protein_Localization_Final.ipynb
├── models/
│   ├── knn_pipeline.joblib
│   ├── rf_model.joblib
│   ├── feature_columns.joblib
│   ├── inv_label_map.joblib
│   └── feature_stats.csv
├── data/
│   └── processed/
└── figures/