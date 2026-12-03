import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Yeast Protein Localization Predictor", page_icon="🧬", layout="centered")
st.title("🧬 Yeast Protein Localization Predictor")
st.write("Prediksi lokasi subseluler protein *Saccharomyces cerevisiae* (`CYT` vs `NUC`) menggunakan **KNN** dan **Random Forest**.")

@st.cache_resource
def load_artifacts():
    knn = joblib.load("models/knn_pipeline.joblib")
    rf = joblib.load("models/rf_model.joblib")
    features = joblib.load("models/feature_columns.joblib")
    inv_map = joblib.load("models/inv_label_map.joblib")
    return knn, rf, features, inv_map

knn_model, rf_model, feature_columns, inv_label_map = load_artifacts()

st.subheader("Input Skor Fitur Protein")
st.caption("Lengkapi seluruh 8 fitur protein di bawah ini. Jika ada fitur yang dikosongkan, prediksi tidak akan dijalankan.")

with st.form("form_prediksi"):
    values = {}
    cols = st.columns(2)
    for i, feat in enumerate(feature_columns):
        with cols[i % 2]:
            values[feat] = st.number_input(
                f"{feat.upper()} (rentang: 0.00–1.00, acuan: 0.50)",
                min_value=0.0,
                max_value=1.0,
                value=None,
                placeholder="Isi nilai 0.00 - 1.00",
                step=0.01,
                format="%.2f"
            )
    submitted = st.form_submit_button("Prediksi Lokasi Protein")

if submitted:
    missing_feats = [
        feat.upper() for feat, val in values.items()
        if val is None or (isinstance(val, float) and not np.isfinite(val))
    ]

    if missing_feats:
        st.error(
            f"Prediksi dibatalkan: ditemukan missing value pada fitur **{', '.join(missing_feats)}**. "
            "Harap isi seluruh 8 fitur terlebih dahulu."
        )
        st.stop()

    data_input = pd.DataFrame([values], columns=feature_columns)

    pred_knn_code = int(knn_model.predict(data_input)[0])
    pred_rf_code = int(rf_model.predict(data_input)[0])

    proba_knn = knn_model.predict_proba(data_input)[0]
    proba_rf = rf_model.predict_proba(data_input)[0]

    pred_knn = inv_label_map[pred_knn_code]
    pred_rf = inv_label_map[pred_rf_code]

    labels_full = {"CYT": "Cytosol (CYT)", "NUC": "Nucleus (NUC)"}

    st.subheader("Hasil Prediksi")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("KNN", labels_full[pred_knn], f"Prob. {pred_knn}: {proba_knn[pred_knn_code]:.1%}")
    with c2:
        st.metric("Random Forest", labels_full[pred_rf], f"Prob. {pred_rf}: {proba_rf[pred_rf_code]:.1%}")

    if pred_knn == pred_rf:
        st.success("Kedua algoritma menghasilkan prediksi kelas yang sama.")
    else:
        st.warning("Kedua algoritma memberikan prediksi kelas yang berbeda.")

    st.write("Ringkasan Input:")
    st.dataframe(data_input, use_container_width=True)

st.divider()
st.caption("Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.")
