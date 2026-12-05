from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Yeast Protein Localization Predictor | CYT vs NUC",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "processed"
FIGURES_DIR = BASE_DIR / "figures"

DEFAULT_FEATURES = ["MCG", "GVH", "ALM", "MIT", "ERL", "POX", "VAC", "NUC"]

FEATURE_GUIDES = {
    "MCG": ("McGeoch's method for signal sequence recognition", "Skor pengenalan sekuens sinyal McGeoch."),
    "GVH": ("von Heijne's method for signal sequence recognition", "Skor pengenalan sekuens sinyal von Heijne."),
    "ALM": ("Score of the ALOM membrane-spanning region prediction program", "Skor prediksi wilayah transmembran ALOM."),
    "MIT": ("Score of discriminant analysis of the amino acid content of N-terminal region", "Skor analisis diskriminan komposisi asam amino ujung N."),
    "ERL": ("Presence of 'HDEL' substring (dichotomous/scaled score)", "Indikasi keberadaan motif retensi retikulum endoplasma (HDEL)."),
    "POX": ("Peroxisomal targeting signal in the C-terminus", "Skor sinyal target peroksisom pada ujung C."),
    "VAC": ("Score of discriminant analysis of the vac/mit/cyt/nuc features", "Skor analisis diskriminan terkait lokalisasi vakuola/seluler."),
    "NUC": ("Score of discriminant analysis of nuclear localization signals", "Skor analisis diskriminan sinyal lokalisasi nukleus (NUC)."),
}

PRESET_CYT = {
    "MCG": 0.42,
    "GVH": 0.45,
    "ALM": 0.48,
    "MIT": 0.25,
    "ERL": 0.50,
    "POX": 0.00,
    "VAC": 0.50,
    "NUC": 0.22,
}

PRESET_NUC = {
    "MCG": 0.55,
    "GVH": 0.52,
    "ALM": 0.50,
    "MIT": 0.20,
    "ERL": 0.50,
    "POX": 0.00,
    "VAC": 0.50,
    "NUC": 0.78,
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #F6F8FB 0%, #EEF2F7 100%);
            color: #0F172A;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1140px;
        }
        .hero-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
            margin-bottom: 1.25rem;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.75rem;
        }
        .bio-pill {
            display: inline-block;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #E6F4F1;
            color: #0F766E;
            border: 1px solid #B2DFDB;
        }
        .bio-pill-blue {
            background: #EFF6FF;
            color: #1D4ED8;
            border-color: #BFDBFE;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
        }
        .hero-sub {
            font-size: 0.98rem;
            color: #475569;
            margin: 0;
            line-height: 1.55;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.25rem 0;
        }
        .section-caption {
            font-size: 0.88rem;
            color: #64748B;
            margin: 0 0 0.9rem 0;
        }
        .result-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #0F766E;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
            margin-top: 0.75rem;
        }
        .result-card-nuc {
            border-left-color: #2563EB;
        }
        .pred-badge {
            display: inline-block;
            padding: 0.3rem 0.8rem;
            border-radius: 8px;
            font-weight: 700;
            font-size: 1.05rem;
            background: #E6F4F1;
            color: #0F766E;
            margin-bottom: 0.4rem;
        }
        .pred-badge-nuc {
            background: #DBEAFE;
            color: #1D4ED8;
        }
        .disclaimer-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            color: #475569;
            font-size: 0.88rem;
            margin-top: 1.5rem;
        }
        div.stButton > button[kind="primary"] {
            background-color: #0F766E;
            border-color: #0F766E;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 10px;
            padding: 0.55rem 1.1rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #115E59;
            border-color: #115E59;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Artifact Loading Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models_and_metadata() -> dict:
    artifacts: dict = {
        "rf": None,
        "knn": None,
        "features": DEFAULT_FEATURES,
        "inv_label_map": {0: "CYT", 1: "NUC"},
        "feature_stats": None,
        "eval_table": None,
        "cv_table": None,
        "fi_table": None,
        "errors": [],
    }

    feat_path = MODELS_DIR / "feature_columns.joblib"
    if feat_path.exists():
        try:
            loaded_cols = joblib.load(feat_path)
            if isinstance(loaded_cols, (list, tuple, pd.Index)) and len(loaded_cols) > 0:
                artifacts["features"] = [str(c) for c in loaded_cols]
        except Exception as exc:
            artifacts["errors"].append(f"Gagal memuat feature_columns.joblib: {exc}")

    label_path = MODELS_DIR / "inv_label_map.joblib"
    if label_path.exists():
        try:
            loaded_map = joblib.load(label_path)
            if isinstance(loaded_map, dict) and len(loaded_map) > 0:
                artifacts["inv_label_map"] = loaded_map
        except Exception as exc:
            artifacts["errors"].append(f"Gagal memuat inv_label_map.joblib: {exc}")

    rf_path = MODELS_DIR / "rf_model.joblib"
    if rf_path.exists():
        try:
            artifacts["rf"] = joblib.load(rf_path)
        except Exception as exc:
            artifacts["errors"].append(f"Gagal memuat rf_model.joblib: {exc}")

    knn_path = MODELS_DIR / "knn_pipeline.joblib"
    if knn_path.exists():
        try:
            artifacts["knn"] = joblib.load(knn_path)
        except Exception as exc:
            artifacts["errors"].append(f"Gagal memuat knn_pipeline.joblib: {exc}")

    stats_path = MODELS_DIR / "feature_stats.csv"
    if stats_path.exists():
        try:
            artifacts["feature_stats"] = pd.read_csv(stats_path)
        except Exception:
            pass

    eval_path = PROCESSED_DIR / "hasil_evaluasi_lengkap.csv"
    if eval_path.exists():
        try:
            artifacts["eval_table"] = pd.read_csv(eval_path)
        except Exception:
            pass

    cv_path = PROCESSED_DIR / "hasil_cv_baseline.csv"
    if cv_path.exists():
        try:
            artifacts["cv_table"] = pd.read_csv(cv_path)
        except Exception:
            pass

    fi_path = PROCESSED_DIR / "feature_importance.csv"
    if fi_path.exists():
        try:
            artifacts["fi_table"] = pd.read_csv(fi_path)
        except Exception:
            pass

    return artifacts


def decode_label(raw_pred, inv_label_map: dict) -> str:
    if raw_pred in inv_label_map:
        return str(inv_label_map[raw_pred])
    try:
        int_key = int(raw_pred)
        if int_key in inv_label_map:
            return str(inv_label_map[int_key])
    except (ValueError, TypeError):
        pass
    return str(raw_pred)


def get_class_probabilities(estimator, X_df: pd.DataFrame, inv_label_map: dict) -> dict[str, float] | None:
    if estimator is None or not hasattr(estimator, "predict_proba"):
        return None
    try:
        probs = estimator.predict_proba(X_df)[0]
        classes = getattr(estimator, "classes_", list(range(len(probs))))
        out: dict[str, float] = {}
        for cls, p in zip(classes, probs):
            label = decode_label(cls, inv_label_map)
            out[label] = out.get(label, 0.0) + float(p)
        return out
    except Exception:
        return None


def run_single_model_prediction(estimator, X_df: pd.DataFrame, inv_label_map: dict) -> dict:
    raw_pred = estimator.predict(X_df)[0]
    label = decode_label(raw_pred, inv_label_map)
    probs = get_class_probabilities(estimator, X_df, inv_label_map)
    return {"label": label, "probs": probs}


# ---------------------------------------------------------------------------
# Session State & Input Validation Helpers
# ---------------------------------------------------------------------------
def init_feature_state(features: list[str]) -> None:
    for feat in features:
        key = f"feat_{feat}"
        if key not in st.session_state:
            st.session_state[key] = None


def apply_preset(features: list[str], preset: dict[str, float]) -> None:
    for feat in features:
        st.session_state[f"feat_{feat}"] = float(preset.get(feat, 0.50))


def clear_inputs(features: list[str]) -> None:
    for feat in features:
        st.session_state[f"feat_{feat}"] = None


def parse_and_validate_inputs(features: list[str]) -> tuple[dict[str, float] | None, list[str], list[str]]:
    """
    Returns (valid_values_dict_or_None, missing_features, out_of_range_alerts).
    Blocks prediction whenever any feature is missing/empty or out of [0.00, 1.00].
    """
    missing: list[str] = []
    out_of_range: list[str] = []
    parsed: dict[str, float] = {}

    for feat in features:
        val = st.session_state.get(f"feat_{feat}", None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            missing.append(feat)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            missing.append(feat)
            continue

        if fval < 0.0 or fval > 1.0:
            out_of_range.append(f"{feat} ({fval:.2f})")
            continue

        parsed[feat] = fval

    if missing or out_of_range:
        return None, missing, out_of_range

    return parsed, [], []


# ---------------------------------------------------------------------------
# UI Renderers
# ---------------------------------------------------------------------------
def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="pill-row">
                <span class="bio-pill">Saccharomyces cerevisiae</span>
                <span class="bio-pill bio-pill-blue">CYT vs NUC</span>
                <span class="bio-pill">KNN &amp; Random Forest</span>
            </div>
            <h1 class="hero-title">🧬 Yeast Protein Localization Predictor</h1>
            <p class="hero-sub">
                Prediksi lokasi subseluler protein <em>Saccharomyces cerevisiae</em> (<strong>CYT</strong> vs <strong>NUC</strong>)
                menggunakan <strong>KNN</strong> dan <strong>Random Forest</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(model_name: str, res: dict) -> None:
    label = res["label"]
    is_nuc = label.upper() == "NUC"
    card_cls = "result-card result-card-nuc" if is_nuc else "result-card"
    badge_cls = "pred-badge pred-badge-nuc" if is_nuc else "pred-badge"
    desc = (
        "Protein diprediksi terlokalisasi di **Nukleus (NUC)** berdasarkan pola skor fitur yang dimasukkan."
        if is_nuc
        else "Protein diprediksi terlokalisasi di **Sitoplasma (CYT)** berdasarkan pola skor fitur yang dimasukkan."
    )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div style="font-size:0.82rem; font-weight:600; color:#64748B; margin-bottom:0.2rem;">
                HASIL PREDIKSI &bull; {model_name}
            </div>
            <span class="{badge_cls}">{label}</span>
            <p style="margin:0.35rem 0 0 0; color:#334155; font-size:0.94rem;">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    probs = res.get("probs")
    if probs:
        prob_df = pd.DataFrame(
            {"Kelas": list(probs.keys()), "Probabilitas": [round(v * 100, 2) for v in probs.values()]}
        ).set_index("Kelas")
        st.caption("Distribusi probabilitas kelas (%)")
        st.bar_chart(prob_df, height=180)
    else:
        st.caption("Estimator ini tidak menyediakan skor probabilitas (`predict_proba`); label kelas ditampilkan langsung.")


def render_feature_profile_chart(values: dict[str, float]) -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Profil Fitur Input (Acuan: 0.50)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Perbandingan nilai 8 fitur protein yang diinput terhadap garis acuan 0.50 pada skala 0.00–1.00.</div>',
        unsafe_allow_html=True,
    )
    chart_df = pd.DataFrame(
        {
            "Fitur": list(values.keys()),
            "Nilai Input": list(values.values()),
            "Acuan (0.50)": [0.50] * len(values),
        }
    ).set_index("Fitur")
    st.bar_chart(chart_df, height=260)
    st.markdown("</div>", unsafe_allow_html=True)


def render_predictor_tab(artifacts: dict) -> None:
    features: list[str] = artifacts["features"]
    inv_label_map: dict = artifacts["inv_label_map"]
    rf_model = artifacts["rf"]
    knn_model = artifacts["knn"]

    available_models: list[str] = []
    if rf_model is not None:
        available_models.append("Random Forest")
    if knn_model is not None:
        available_models.append("KNN")
    if len(available_models) == 2:
        available_models.append("Bandingkan Keduanya (Side-by-Side)")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Input Skor Fitur Protein</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Lengkapi seluruh 8 fitur protein di bawah ini. Jika ada fitur yang dikosongkan, prediksi tidak akan dijalankan.</div>',
        unsafe_allow_html=True,
    )

    # Top controls: Model choice + Presets + Clear
    ctrl_col1, ctrl_col2 = st.columns([1.3, 1.7])
    with ctrl_col1:
        if available_models:
            selected_mode = st.selectbox("Pilih Model Prediksi", options=available_models, index=0)
        else:
            selected_mode = None
            st.error("Tidak ada model (.joblib) yang berhasil dimuat dari folder `models/`.")

    with ctrl_col2:
        st.write("")
        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            if st.button("Contoh Profil CYT", use_container_width=True):
                apply_preset(features, PRESET_CYT)
                st.rerun()
        with p_col2:
            if st.button("Contoh Profil NUC", use_container_width=True):
                apply_preset(features, PRESET_NUC)
                st.rerun()
        with p_col3:
            if st.button("Reset / Kosongkan Input", use_container_width=True):
                clear_inputs(features)
                st.rerun()

    # Live completion counter
    filled_count = sum(
        1
        for feat in features
        if st.session_state.get(f"feat_{feat}") is not None
        and not (isinstance(st.session_state.get(f"feat_{feat}"), float) and np.isnan(st.session_state.get(f"feat_{feat}")))
    )
    st.progress(filled_count / max(len(features), 1), text=f"Status Kelengkapan: {filled_count} / {len(features)} fitur terisi")

    # 2-column grid for the 8 protein features
    for row_start in range(0, len(features), 2):
        cols = st.columns(2, gap="medium")
        for idx, col in enumerate(cols):
            feat_idx = row_start + idx
            if feat_idx >= len(features):
                break
            feat = features[feat_idx]
            with col:
                st.number_input(
                    label=f"{feat} (rentang: 0.00–1.00, acuan: 0.50)",
                    min_value=0.00,
                    max_value=1.00,
                    step=0.01,
                    format="%.2f",
                    placeholder="Isi nilai 0.00 - 1.00",
                    key=f"feat_{feat}",
                )

    predict_clicked = st.button("Prediksi Lokasi Protein", type="primary", disabled=(selected_mode is None))
    st.markdown("</div>", unsafe_allow_html=True)

    # Validation & Prediction execution
    if predict_clicked and selected_mode is not None:
        valid_values, missing, out_of_range = parse_and_validate_inputs(features)

        if missing:
            st.warning(
                f"Prediksi dibatalkan: masih ada {len(missing)} fitur yang belum diisi ({', '.join(missing)}). "
                "Lengkapi seluruh 8 fitur terlebih dahulu."
            )
            return

        if out_of_range:
            st.warning(
                f"Peringatan nilai di luar rentang / outlier (0.00–1.00): {', '.join(out_of_range)}. "
                "Periksa kembali nilai input sebelum menjalankan prediksi."
            )
            return

        X_input = pd.DataFrame([[valid_values[f] for f in features]], columns=features)

        # Mild outlier/reference alert (e.g., far from 0.50 reference or extreme boundary)
        extreme_feats = [f"{k}={v:.2f}" for k, v in valid_values.items() if v <= 0.02 or v >= 0.98]
        if extreme_feats:
            st.info(f"Catatan rentang ekstrem: {', '.join(extreme_feats)} berada di batas bawah/atas skala 0.00–1.00.")

        try:
            if selected_mode == "Random Forest":
                res = run_single_model_prediction(rf_model, X_input, inv_label_map)
                render_prediction_card("Random Forest", res)
            elif selected_mode == "KNN":
                res = run_single_model_prediction(knn_model, X_input, inv_label_map)
                render_prediction_card("KNN", res)
            else:
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    res_rf = run_single_model_prediction(rf_model, X_input, inv_label_map)
                    render_prediction_card("Random Forest", res_rf)
                with c2:
                    res_knn = run_single_model_prediction(knn_model, X_input, inv_label_map)
                    render_prediction_card("KNN", res_knn)

            render_feature_profile_chart(valid_values)
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat menjalankan prediksi: {exc}")


def render_evaluation_tab(artifacts: dict) -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Ringkasan Evaluasi &amp; Artefak Eksperimen</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Metrik evaluasi dan visualisasi yang tersimpan dari proses pelatihan model pada dataset Yeast (CYT vs NUC).</div>',
        unsafe_allow_html=True,
    )

    if artifacts["eval_table"] is not None:
        st.markdown("**Hasil Evaluasi Lengkap**")
        st.dataframe(artifacts["eval_table"], use_container_width=True)

    if artifacts["cv_table"] is not None:
        st.markdown("**Hasil Cross-Validation Baseline**")
        st.dataframe(artifacts["cv_table"], use_container_width=True)

    if artifacts["fi_table"] is not None:
        st.markdown("**Feature Importance**")
        st.dataframe(artifacts["fi_table"], use_container_width=True)

    figure_items = [
        ("roc_dan_perbandingan_final.png", "ROC & Perbandingan Model Final"),
        ("confusion_matrix_final.png", "Confusion Matrix Final"),
        ("confusion_matrix_baseline.png", "Confusion Matrix Baseline"),
        ("feature_importance.png", "Feature Importance Plot"),
        ("distribusi_kelas.png", "Distribusi Kelas"),
        ("korelasi.png", "Matriks Korelasi Fitur"),
        ("boxplot_fitur.png", "Boxplot Fitur"),
        ("histogram_fitur.png", "Histogram Fitur"),
    ]

    existing_figs = [(FIGURES_DIR / fname, caption) for fname, caption in figure_items if (FIGURES_DIR / fname).exists()]
    if existing_figs:
        st.markdown("**Visualisasi Tersimpan (`figures/`)**")
        for idx in range(0, len(existing_figs), 2):
            cols = st.columns(2, gap="medium")
            for offset, col in enumerate(cols):
                if idx + offset < len(existing_figs):
                    fpath, caption = existing_figs[idx + offset]
                    with col:
                        st.image(str(fpath), caption=caption, use_container_width=True)
    elif artifacts["eval_table"] is None and artifacts["cv_table"] is None:
        st.info("Belum ada berkas evaluasi atau gambar tambahan yang tersedia pada direktori proyek saat ini.")

    st.markdown("</div>", unsafe_allow_html=True)


def render_guide_tab(features: list[str]) -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Panduan Fitur &amp; Kelas Lokalisasi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Seluruh fitur berada pada rentang <strong>0.00–1.00</strong> dengan nilai acuan <strong>0.50</strong>.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        * **CYT (Sitoplasma):** Lokasi cairan intraseluler tempat berbagai proses metabolisme dan sintesis protein berlangsung.
        * **NUC (Nukleus):** Kompartemen ber membran yang memuat materi genetik dan mengatur regulasi transkripsi.
        * **Acuan 0.50:** Titik tengah referensi pada rentang fitur ternormalisasi `0.00–1.00` untuk memudahkan pembacaan profil fitur.
        """
    )

    rows = []
    for feat in features:
        eng_desc, id_desc = FEATURE_GUIDES.get(feat, ("Protein sequence feature", "Fitur sekuens protein ragi."))
        rows.append({"Fitur": feat, "Penjelasan (ID)": id_desc, "Referensi": eng_desc})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_custom_css()
    render_header()

    artifacts = load_models_and_metadata()
    for err in artifacts["errors"]:
        st.warning(err)

    init_feature_state(artifacts["features"])

    tab_pred, tab_eval, tab_guide = st.tabs(
        ["Prediktor Utama", "Eksplorasi & Evaluasi Model", "Panduan Fitur"]
    )

    with tab_pred:
        render_predictor_tab(artifacts)

    with tab_eval:
        render_evaluation_tab(artifacts)

    with tab_guide:
        render_guide_tab(artifacts["features"])

    st.markdown(
        """
        <div class="disclaimer-box">
            Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
