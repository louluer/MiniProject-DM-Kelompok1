Prediksi Lokasi Subseluler Protein *Saccharomyces cerevisiae* (`CYT` vs `NUC`)

Aplikasi klasifikasi biner berbasis **Streamlit** untuk memprediksi lokasi subseluler protein ragi (*Saccharomyces cerevisiae*) pada kompartemen **Cytosol (`CYT`)** dan **Nucleus (`NUC`)** menggunakan perbandingan algoritma **K-Nearest Neighbors (KNN)** dan **Random Forest**.

Proyek ini disusun untuk memenuhi tugas **Mini Project Mata Kuliah Data Mining** — Program Studi S1 Bioinformatika.

---

Anggota Kelompok & Pembagian Peran
* **Kelompok:** `<1>`
* **Anggota:**
  1. `<Rafeyfa Rabbani Lubna Azizah>` (`<255091200111020>`) — `<Analisis Data & Praproses>`
  2. `<Evelyna Rindra Marshaniswa>` (`<255091200111032>`) — `<Praproses & Pemodelan>`
  3. `<Amanda Putri Susilo>` (`<255091200111028>`) — `<Evaluasi Data>`
  4. `<Louisa Lunaioan E.>` (`<255091200111030>`) — `<Pengembang Aplikasi Streamlit>`
  5. `<Dyah Ratna Ardliyani Ayu Ning Tyas>` (`<255091200111006>`) — `<Penyusun Laporan & Dokumentasi>`

---
Link Repository and Link Appsnya
* **Repositori GitHub:** https://github.com/louluer/MiniProject-DM-Kelompok1
* **Aplikasi Web Streamlit:** https://miniproject-dm-kelompok1-wl2a8yzfzwnkuvwpkychqu.streamlit.app
---

## Sumber Data
* **Dataset:** UCI Machine Learning Repository — *Yeast* (`id=110`)
* **Link:** https://archive.ics.uci.edu/dataset/110/yeast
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
