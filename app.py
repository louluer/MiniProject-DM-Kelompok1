from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Yeast Protein Localization Predictor",
    page_icon="🧬",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F6F8FB;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 780px;
    }
    .hero-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F766E;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
    }
    .hero-desc {
        font-size: 0.96rem;
        color: #475569;
        margin: 0;
    }
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #0F766E;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.1rem;
    }
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #115E59;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🧬 Yeast Protein Localization Predictor</div>
        <p class="hero-desc">
            Prediksi lokasi subseluler protein <em>Saccharomyces cerevisiae</em> (<strong>CYT</strong> vs <strong>NUC</strong>)
            menggunakan <strong>KNN</strong> dan <strong>Random Forest</strong>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
REQUIRED_FILES = [
    "knn_pipeline.joblib",
    "rf_model.joblib",
    "feature_columns.joblib",
    "inv_label_map.joblib",
]


def resolve_file(filename: str, subdirs: list[str] | None = None) -> Path | None:
    subdirs = subdirs or ["", "models", "processed", "figures"]
    for sub in subdirs:
        candidate = (BASE_DIR / sub / filename) if sub else (BASE_DIR / filename)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


@st.cache_resource
def load_artifacts():
    knn_path = resolve_file("knn_pipeline.joblib", ["models", ""])
    rf_path = resolve_file("rf_model.joblib", ["models", ""])
    feat_path = resolve_file("feature_columns.joblib", ["models", ""])
    map_path = resolve_file("inv_label_map.joblib", ["models", ""])

    missing = [
        name
        for name, p in [
            ("knn_pipeline.joblib", knn_path),
            ("rf_model.joblib", rf_path),
            ("feature_columns.joblib", feat_path),
            ("inv_label_map.joblib", map_path),
        ]
        if p is None
    ]
    if missing:
        return None, missing

    knn = joblib.load(knn_path)
    rf = joblib.load(rf_path)
    features = joblib.load(feat_path)
    inv_map = joblib.load(map_path)
    return (knn, rf, features, inv_map), []


loaded, missing_files = load_artifacts()

if missing_files:
    root_files = sorted([p.name for p in BASE_DIR.iterdir() if p.is_file()])
    st.error(
        f"File model belum ditemukan: **{', '.join(missing_files)}**. "
        f"File di root repo saat ini: `{root_files}`."
    )
    st.caption("Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.")
    st.stop()

try:
    knn_model, rf_model, feature_columns, inv_label_map = loaded
except Exception as exc:
    st.error(f"Gagal memuat artefak model: {exc}")
    st.stop()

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
                format="%.2f",
            )
    submitted = st.form_submit_button("Prediksi Lokasi Protein")

if submitted:
    missing_feats = [
        feat.upper()
        for feat, val in values.items()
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
        st.metric("KNN", labels_full.get(pred_knn, pred_knn), f"Prob. {pred_knn}: {proba_knn[pred_knn_code]:.1%}")
    with c2:
        st.metric("Random Forest", labels_full.get(pred_rf, pred_rf), f"Prob. {pred_rf}: {proba_rf[pred_rf_code]:.1%}")

    if pred_knn == pred_rf:
        st.success("Kedua algoritma menghasilkan prediksi kelas yang sama.")
    else:
        st.warning("Kedua algoritma memberikan prediksi kelas yang berbeda.")

    st.write("Ringkasan Input:")
    st.dataframe(data_input, use_container_width=True)

st.divider()
st.caption("Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.")
