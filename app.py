from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman & Palet Bioinformatika
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Yeast Protein Localization Predictor | CYT vs NUC",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

FEATURE_METADATA = {
    "mcg": {
        "group": "Sinyal Sekresi & Membran",
        "title": "McGeoch Signal Sequence",
        "desc": "Skor pengenalan sekuens sinyal berbasis metode McGeoch.",
    },
    "gvh": {
        "group": "Sinyal Sekresi & Membran",
        "title": "von Heijne Signal Sequence",
        "desc": "Skor pengenalan sekuens sinyal berbasis metode von Heijne.",
    },
    "alm": {
        "group": "Sinyal Sekresi & Membran",
        "title": "ALOM Membrane-Spanning",
        "desc": "Skor prediksi wilayah transmembran (ALOM).",
    },
    "mit": {
        "group": "Target Organel & Retensi",
        "title": "Mitochondrial N-Terminal",
        "desc": "Skor analisis diskriminan komposisi asam amino ujung N.",
    },
    "erl": {
        "group": "Target Organel & Retensi",
        "title": "ER Retention (HDEL)",
        "desc": "Indikasi motif retensi retikulum endoplasma (HDEL).",
    },
    "pox": {
        "group": "Target Organel & Retensi",
        "title": "Peroxisomal C-Terminus",
        "desc": "Skor sinyal penargetan peroksisom pada ujung C.",
    },
    "vac": {
        "group": "Diskriminan Vakuola & Nukleus",
        "title": "Vacuolar/Cellular Discriminant",
        "desc": "Skor analisis diskriminan lokalisasi vakuola/sitoplasma.",
    },
    "nuc": {
        "group": "Diskriminan Vakuola & Nukleus",
        "title": "Nuclear Localization Signal",
        "desc": "Skor analisis diskriminan sinyal lokalisasi nukleus (NUC).",
    },
}

PRESET_CYT = {
    "mcg": 0.44,
    "gvh": 0.46,
    "alm": 0.49,
    "mit": 0.24,
    "erl": 0.50,
    "pox": 0.00,
    "vac": 0.51,
    "nuc": 0.22,
}

PRESET_NUC = {
    "mcg": 0.54,
    "gvh": 0.51,
    "alm": 0.50,
    "mit": 0.21,
    "erl": 0.50,
    "pox": 0.00,
    "vac": 0.50,
    "nuc": 0.78,
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #F6F8FB 0%, #EDF2F7 100%);
            color: #0F172A;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }
        /* Hero Header */
        .hero-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0F766E;
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.75rem;
        }
        .pill-teal {
            background: #E6F4F1;
            color: #0F766E;
            border: 1px solid #B2DFDB;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .pill-indigo {
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .hero-title {
            font-size: 1.8rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: #475569;
            margin: 0;
            line-height: 1.55;
        }
        /* Native Container Cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        /* Result Cards */
        .pred-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #0F766E;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
        }
        .pred-card-nuc {
            border-left-color: #2563EB;
        }
        .pred-model-tag {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .pred-class-badge {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 8px;
            font-size: 1.05rem;
            font-weight: 700;
            background: #E6F4F1;
            color: #0F766E;
        }
        .pred-class-badge-nuc {
            background: #DBEAFE;
            color: #1D4ED8;
        }
        .pred-prob-text {
            margin-top: 0.45rem;
            font-size: 0.9rem;
            color: #334155;
        }
        /* Buttons */
        div.stButton > button[kind="primary"] {
            background-color: #0F766E !important;
            border-color: #0F766E !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 9px !important;
            padding: 0.55rem 1.2rem !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #115E59 !important;
            border-color: #115E59 !important;
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="secondary"] {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
            color: #0F172A !important;
            font-weight: 500 !important;
            border-radius: 9px !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            background-color: #E2E8F0 !important;
            border-color: #94A3B8 !important;
        }
        /* Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            color: #475569 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0F766E !important;
        }
        /* Disclaimer */
        .disclaimer-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            color: #475569;
            font-size: 0.86rem;
            margin-top: 1.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 2. Pemuatan Artefak Model & Asset (Root maupun Subfolder)
# ---------------------------------------------------------------------------
def resolve_file(filename: str, subdirs: list[str] | None = None) -> Path | None:
    subdirs = subdirs or ["", "models", "processed", "figures"]
    for sub in subdirs:
        candidate = (BASE_DIR / sub / filename) if sub else (BASE_DIR / filename)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


@st.cache_resource(show_spinner=False)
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
    features = list(joblib.load(feat_path))
    inv_map = joblib.load(map_path)
    return (knn, rf, features, inv_map), []


@st.cache_data(show_spinner=False)
def load_optional_csv(filename: str) -> pd.DataFrame | None:
    path = resolve_file(filename, ["processed", "models", ""])
    if path is None:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3. Helper State, Validasi, & Prediksi
# ---------------------------------------------------------------------------
def ensure_state(feature_columns: list[str]) -> None:
    for feat in feature_columns:
        key = f"input_{feat}"
        if key not in st.session_state:
            st.session_state[key] = None


def apply_preset(feature_columns: list[str], preset_dict: dict[str, float]) -> None:
    for feat in feature_columns:
        val = preset_dict.get(feat.lower(), preset_dict.get(feat.upper(), 0.50))
        st.session_state[f"input_{feat}"] = float(val)


def reset_inputs(feature_columns: list[str]) -> None:
    for feat in feature_columns:
        st.session_state[f"input_{feat}"] = None


def predict_with_model(model, data_input: pd.DataFrame, inv_label_map: dict) -> dict:
    pred_code = int(model.predict(data_input)[0])
    pred_label = inv_label_map[pred_code]
    proba = model.predict_proba(data_input)[0] if hasattr(model, "predict_proba") else None
    prob_map = None
    if proba is not None:
        prob_map = {
            inv_label_map[idx]: float(proba[idx])
            for idx in range(len(proba))
            if idx in inv_label_map
        }
    return {
        "code": pred_code,
        "label": pred_label,
        "proba": proba,
        "prob_map": prob_map,
    }


def render_model_result(model_name: str, result: dict) -> None:
    labels_full = {"CYT": "Cytosol (CYT)", "NUC": "Nucleus (NUC)"}
    pred_code = result["code"]
    pred_label = result["label"]
    proba = result["proba"]
    is_nuc = str(pred_label).upper() == "NUC"

    card_cls = "pred-card pred-card-nuc" if is_nuc else "pred-card"
    badge_cls = "pred-class-badge pred-class-badge-nuc" if is_nuc else "pred-class-badge"
    display_label = labels_full.get(pred_label, pred_label)

    prob_line = (
        f"Probabilitas <strong>{pred_label}</strong>: <strong>{proba[pred_code]:.1%}</strong>"
        if proba is not None
        else "Skor probabilitas tidak tersedia pada estimator ini."
    )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="pred-model-tag">{model_name}</div>
            <span class="{badge_cls}">{display_label}</span>
            <div class="pred-prob-text">{prob_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result["prob_map"]:
        prob_df = pd.DataFrame(
            {
                "Kelas": list(result["prob_map"].keys()),
                "Probabilitas (%)": [round(v * 100, 2) for v in result["prob_map"].values()],
            }
        ).set_index("Kelas")
        st.bar_chart(prob_df, height=170)


# ---------------------------------------------------------------------------
# 4. Tampilan Utama
# ---------------------------------------------------------------------------
inject_css()

st.markdown(
    """
    <div class="hero-card">
        <div class="badge-row">
            <span class="pill-teal">Saccharomyces cerevisiae</span>
            <span class="pill-indigo">CYT vs NUC</span>
            <span class="pill-teal">KNN &amp; Random Forest</span>
        </div>
        <div class="hero-title">🧬 Yeast Protein Localization Predictor</div>
        <p class="hero-subtitle">
            Prediksi lokasi subseluler protein <em>Saccharomyces cerevisiae</em> (<code>CYT</code> vs <code>NUC</code>)
            menggunakan <strong>KNN</strong> dan <strong>Random Forest</strong> berdasarkan 8 skor fitur sekuens protein.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

loaded, missing_files = load_artifacts()
if missing_files:
    root_files = sorted([p.name for p in BASE_DIR.iterdir() if p.is_file()])
    st.error(
        f"File model belum ditemukan: **{', '.join(missing_files)}**. "
        f"File yang terdeteksi saat ini: `{root_files}`."
    )
    st.caption("Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.")
    st.stop()

try:
    knn_model, rf_model, feature_columns, inv_label_map = loaded
except Exception as exc:
    st.error(f"Gagal memuat artefak model: {exc}")
    st.stop()

ensure_state(feature_columns)

tab_pred, tab_eval, tab_guide = st.tabs(
    ["Prediktor Utama", "Eksplorasi & Evaluasi Model", "Panduan Fitur"]
)

# ===========================================================================
# TAB 1: PREDIKTOR UTAMA
# ===========================================================================
with tab_pred:
    with st.container(border=True):
        st.subheader("Input Skor Fitur Protein")
        st.caption(
            "Lengkapi seluruh 8 fitur protein di bawah ini. Jika ada fitur yang dikosongkan, prediksi tidak akan dijalankan."
        )

        # Bar kontrol atas: pilih mode model & tombol preset cepat
        ctrl_left, ctrl_right = st.columns([1.25, 1.75])
        with ctrl_left:
            model_mode = st.selectbox(
                "Mode Model Prediksi",
                options=[
                    "Bandingkan Keduanya (KNN & Random Forest)",
                    "Random Forest",
                    "KNN",
                ],
                index=0,
            )

        with ctrl_right:
            st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Contoh Profil CYT", use_container_width=True):
                    apply_preset(feature_columns, PRESET_CYT)
                    st.rerun()
            with b2:
                if st.button("Contoh Profil NUC", use_container_width=True):
                    apply_preset(feature_columns, PRESET_NUC)
                    st.rerun()
            with b3:
                if st.button("Reset / Kosongkan Input", use_container_width=True):
                    reset_inputs(feature_columns)
                    st.rerun()

        # Indikator progres pengisian fitur secara real-time
        filled_count = sum(
            1
            for feat in feature_columns
            if st.session_state.get(f"input_{feat}") is not None
            and np.isfinite(float(st.session_state.get(f"input_{feat}")))
        )
        st.progress(
            filled_count / max(len(feature_columns), 1),
            text=f"Kelengkapan Input: {filled_count} / {len(feature_columns)} fitur terisi",
        )

        # Grid 2 kolom untuk 8 input fitur dengan tooltip deskripsi singkat
        cols = st.columns(2, gap="medium")
        values = {}
        for i, feat in enumerate(feature_columns):
            meta = FEATURE_METADATA.get(feat.lower(), {})
            help_text = f"{meta.get('title', feat.upper())}: {meta.get('desc', '')} (Rentang 0.00–1.00, acuan 0.50)"
            with cols[i % 2]:
                values[feat] = st.number_input(
                    f"{feat.upper()} (rentang: 0.00–1.00, acuan: 0.50)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    format="%.2f",
                    placeholder="Isi nilai 0.00 - 1.00",
                    help=help_text,
                    key=f"input_{feat}",
                )

        submitted = st.button("Prediksi Lokasi Protein", type="primary")

    if submitted:
        missing_feats = [
            feat.upper()
            for feat, val in values.items()
            if val is None or (isinstance(val, float) and not np.isfinite(val))
        ]
        out_of_range_feats = [
            f"{feat.upper()} ({val:.2f})"
            for feat, val in values.items()
            if val is not None and np.isfinite(val) and (val < 0.0 or val > 1.0)
        ]

        if missing_feats:
            st.error(
                f"Prediksi dibatalkan: ditemukan missing value pada fitur **{', '.join(missing_feats)}**. "
                "Harap isi seluruh 8 fitur terlebih dahulu."
            )
            st.stop()

        if out_of_range_feats:
            st.warning(
                f"Prediksi dibatalkan: nilai di luar rentang 0.00–1.00 terdeteksi pada **{', '.join(out_of_range_feats)}**."
            )
            st.stop()

        extreme_vals = [
            f"{feat.upper()}={val:.2f}"
            for feat, val in values.items()
            if val <= 0.02 or val >= 0.98
        ]
        if extreme_vals:
            st.info(
                f"Catatan nilai batas ekstrem (mendekati 0.00 atau 1.00): {', '.join(extreme_vals)}."
            )

        data_input = pd.DataFrame([values], columns=feature_columns)

        with st.container(border=True):
            st.subheader("Hasil Prediksi")

            if model_mode == "Random Forest":
                res_rf = predict_with_model(rf_model, data_input, inv_label_map)
                render_model_result("Random Forest", res_rf)
            elif model_mode == "KNN":
                res_knn = predict_with_model(knn_model, data_input, inv_label_map)
                render_model_result("KNN", res_knn)
            else:
                res_knn = predict_with_model(knn_model, data_input, inv_label_map)
                res_rf = predict_with_model(rf_model, data_input, inv_label_map)

                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    render_model_result("KNN", res_knn)
                with c2:
                    render_model_result("Random Forest", res_rf)

                if res_knn["label"] == res_rf["label"]:
                    st.success("Kedua algoritma menghasilkan prediksi kelas yang sama.")
                else:
                    st.warning("Kedua algoritma memberikan prediksi kelas yang berbeda.")

            st.markdown("**Profil Skor Fitur Input vs Acuan (0.50)**")
            profile_df = pd.DataFrame(
                {
                    "Fitur": [f.upper() for f in feature_columns],
                    "Skor Input": [float(values[f]) for f in feature_columns],
                    "Acuan (0.50)": [0.50] * len(feature_columns),
                }
            ).set_index("Fitur")
            st.bar_chart(profile_df, height=250)

            with st.expander("Lihat Tabel Ringkasan Input"):
                st.dataframe(data_input, use_container_width=True)


# ===========================================================================
# TAB 2: EKSPLORASI & EVALUASI MODEL
# ===========================================================================
with tab_eval:
    with st.container(border=True):
        st.subheader("Evaluasi & Visualisasi Model")
        st.caption(
            "Ringkasan performa cross-validation, evaluasi uji, dan visualisasi dataset Yeast (CYT vs NUC)."
        )

        eval_df = load_optional_csv("hasil_evaluasi_lengkap.csv")
        cv_df = load_optional_csv("hasil_cv_baseline.csv")
        fi_df = load_optional_csv("feature_importance.csv")

        if eval_df is not None:
            st.markdown("**Hasil Evaluasi Lengkap**")
            st.dataframe(eval_df, use_container_width=True, hide_index=True)

        if cv_df is not None:
            st.markdown("**Hasil Cross-Validation Baseline**")
            st.dataframe(cv_df, use_container_width=True, hide_index=True)

        if fi_df is not None:
            st.markdown("**Feature Importance**")
            st.dataframe(fi_df, use_container_width=True, hide_index=True)

        figure_specs = [
            ("roc_dan_perbandingan_final.png", "Kurva ROC & Perbandingan Model Final"),
            ("confusion_matrix_final.png", "Confusion Matrix Model Final"),
            ("confusion_matrix_baseline.png", "Confusion Matrix Baseline"),
            ("feature_importance.png", "Feature Importance"),
            ("distribusi_kelas.png", "Distribusi Kelas (CYT vs NUC)"),
            ("korelasi.png", "Matriks Korelasi Antar Fitur"),
            ("boxplot_fitur.png", "Boxplot Distribusi Fitur"),
            ("histogram_fitur.png", "Histogram Distribusi Fitur"),
        ]

        found_figures = []
        for fname, caption in figure_specs:
            fpath = resolve_file(fname, ["figures", ""])
            if fpath is not None:
                found_figures.append((fpath, caption))

        if found_figures:
            st.markdown("**Visualisasi Eksperimen**")
            for idx in range(0, len(found_figures), 2):
                fig_cols = st.columns(2, gap="medium")
                for offset, col in enumerate(fig_cols):
                    if idx + offset < len(found_figures):
                        img_path, img_cap = found_figures[idx + offset]
                        with col:
                            st.image(str(img_path), caption=img_cap, use_container_width=True)
        elif eval_df is None and cv_df is None and fi_df is None:
            st.info("Berkas evaluasi CSV atau gambar visualisasi belum tersedia di direktori proyek.")


# ===========================================================================
# TAB 3: PANDUAN FITUR
# ===========================================================================
with tab_guide:
    with st.container(border=True):
        st.subheader("Panduan Fitur & Kelas Lokalisasi Protein")
        st.caption(
            "Seluruh atribut numerik berada pada skala ternormalisasi 0.00–1.00 dengan nilai acuan tengah 0.50."
        )

        g1, g2 = st.columns(2, gap="medium")
        with g1:
            st.info(
                "**Cytosol (CYT)** — Cairan intraseluler tempat berlangsungnya berbagai jalur metabolisme dan sintesis protein seluler."
            )
        with g2:
            st.info(
                "**Nucleus (NUC)** — Kompartemen inti sel bermembran yang menyimpan materi genetik dan mengatur ekspresi gen."
            )

        guide_rows = []
        for feat in feature_columns:
            meta = FEATURE_METADATA.get(feat.lower(), {})
            guide_rows.append(
                {
                    "Kode Fitur": feat.upper(),
                    "Kategori": meta.get("group", "Fitur Sekuens"),
                    "Nama Atribut": meta.get("title", feat.upper()),
                    "Deskripsi": meta.get("desc", "Skor atribut sekuens protein S. cerevisiae."),
                    "Rentang / Acuan": "0.00–1.00 (Acuan: 0.50)",
                }
            )
        st.dataframe(pd.DataFrame(guide_rows), use_container_width=True, hide_index=True)

st.markdown(
    """
    <div class="disclaimer-box">
        Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.
    </div>
    """,
    unsafe_allow_html=True,
)
