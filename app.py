from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Yeast Protein Localization Predictor | CYT vs NUC",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

FEATURE_METADATA = {
    "mcg": ("Sinyal Sekresi & Membran", "McGeoch Signal Sequence", "Skor pengenalan sekuens sinyal berbasis metode McGeoch."),
    "gvh": ("Sinyal Sekresi & Membran", "von Heijne Signal Sequence", "Skor pengenalan sekuens sinyal berbasis metode von Heijne."),
    "alm": ("Sinyal Sekresi & Membran", "ALOM Membrane-Spanning", "Skor prediksi wilayah transmembran (ALOM)."),
    "mit": ("Target Organel & Retensi", "Mitochondrial N-Terminal", "Skor analisis diskriminan komposisi asam amino ujung N."),
    "erl": ("Target Organel & Retensi", "ER Retention (HDEL)", "Indikasi motif retensi retikulum endoplasma (HDEL)."),
    "pox": ("Target Organel & Retensi", "Peroxisomal C-Terminus", "Skor sinyal penargetan peroksisom pada ujung C."),
    "vac": ("Diskriminan Vakuola & Nukleus", "Vacuolar/Cellular Discriminant", "Skor analisis diskriminan lokalisasi vakuola/sitoplasma."),
    "nuc": ("Diskriminan Vakuola & Nukleus", "Nuclear Localization Signal", "Skor analisis diskriminan sinyal lokalisasi nukleus (NUC)."),
}

PRESET_CYT = {"mcg": 0.44, "gvh": 0.46, "alm": 0.49, "mit": 0.24, "erl": 0.50, "pox": 0.00, "vac": 0.51, "nuc": 0.22}
PRESET_NUC = {"mcg": 0.54, "gvh": 0.51, "alm": 0.50, "mit": 0.21, "erl": 0.50, "pox": 0.00, "vac": 0.50, "nuc": 0.78}


def html_box(content: str) -> None:
    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)


def apply_cute_warm_theme() -> None:
    fonts = (
        "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?"
        "family=Fredoka:wght@500;600;700&family=Quicksand:wght@500;600;700&display=swap'>"
    )
    rules = (
        "<style>"
        ".stApp{background:linear-gradient(180deg,#FAF3E6 0%,#F6E8D5 100%);color:#3B2314;font-family:'Quicksand',sans-serif;}"
        ".block-container{padding-top:2rem;padding-bottom:3rem;max-width:1080px;}"
        "h1,h2,h3,.hero-title,.pred-badge{font-family:'Fredoka',sans-serif !important;color:#3B2314;letter-spacing:0.01em;}"
        "p,label,span,div,caption,.stMarkdown,input,button{font-family:'Quicksand',sans-serif;}"
        /* Kartu utama */
        "div[data-testid='stVerticalBlockBorderWrapper']{background:#FFFDF9;border:2px solid #EAD8C0 !important;border-radius:20px !important;box-shadow:0 6px 18px rgba(59,35,20,0.05);}"
        ".hero-card{background:#FFFDF9;border:2px solid #EAD8C0;border-left:7px solid #C84B31;border-radius:22px;padding:1.5rem 1.75rem;margin-bottom:1.25rem;box-shadow:0 8px 22px rgba(59,35,20,0.06);}"
        ".hero-title{font-size:1.9rem;font-weight:700;margin:0 0 0.35rem 0;}"
        ".hero-sub{font-size:0.98rem;font-weight:600;color:#6E4E37;margin:0;line-height:1.55;}"
        ".badge-row{display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.75rem;}"
        ".pill-butter{background:#FCE38A;color:#3B2314;border:1.5px solid #E5BE4B;padding:0.25rem 0.75rem;border-radius:999px;font-size:0.8rem;font-weight:700;}"
        ".pill-blush{background:#FAD4DC;color:#3B2314;border:1.5px solid #EEAAB8;padding:0.25rem 0.75rem;border-radius:999px;font-size:0.8rem;font-weight:700;}"
        /* Kartu hasil */
        ".pred-card{background:#FFFDF9;border:2px solid #EAD8C0;border-left:7px solid #D9822B;border-radius:18px;padding:1.15rem 1.25rem;margin-bottom:0.65rem;}"
        ".pred-card-nuc{border-left-color:#C84B31;}"
        ".pred-tag{font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#6E4E37;margin-bottom:0.3rem;}"
        ".pred-badge{display:inline-block;padding:0.3rem 0.85rem;border-radius:12px;font-size:1.1rem;font-weight:700;background:#FCE38A;color:#3B2314;border:1.5px solid #E5BE4B;}"
        ".pred-badge-nuc{background:#FAD4DC;color:#A63A23;border:1.5px solid #EEAAB8;}"
        ".pred-prob{margin-top:0.5rem;font-size:0.92rem;font-weight:600;color:#3B2314;}"
        /* Ganti warna biru bawaan st.info & progress bar ke butter/peach hangat */
        "div[data-testid='stAlert']{background-color:#FFF4D6 !important;color:#3B2314 !important;border:1.5px solid #E8C468 !important;border-radius:14px !important;}"
        "div[data-testid='stAlert'] svg{fill:#C84B31 !important;color:#C84B31 !important;}"
        "div[data-testid='stProgress'] > div > div > div > div{background-color:#C84B31 !important;}"
        /* Tombol */
        "div.stButton>button[kind='primary']{background:#C84B31 !important;border:2px solid #C84B31 !important;color:#FFFDF9 !important;font-weight:700 !important;border-radius:14px !important;}"
        "div.stButton>button[kind='primary']:hover{background:#A63A23 !important;border-color:#A63A23 !important;color:#FFFDF9 !important;}"
        "div.stButton>button[kind='secondary']{background:#FFF8E7 !important;border:2px solid #EAD8C0 !important;color:#3B2314 !important;font-weight:700 !important;border-radius:14px !important;}"
        "div.stButton>button[kind='secondary']:hover{background:#FCE38A !important;border-color:#D9822B !important;}"
        /* Tab & fokus input */
        "button[data-baseweb='tab']{font-family:'Fredoka',sans-serif !important;font-size:1rem !important;font-weight:600 !important;color:#6E4E37 !important;}"
        "button[data-baseweb='tab'][aria-selected='true']{color:#C84B31 !important;}"
        "div[data-baseweb='tab-highlight']{background-color:#C84B31 !important;}"
        ".disclaimer-box{background:#FFFDF9;border:2px solid #EAD8C0;border-radius:16px;padding:0.9rem 1.15rem;color:#6E4E37;font-weight:600;font-size:0.88rem;margin-top:1.5rem;}"
        "</style>"
    )
    html_box(fonts + rules)


def resolve_file(filename: str, subdirs: list[str] | None = None) -> Path | None:
    for sub in (subdirs or ["", "models", "processed", "figures"]):
        candidate = (BASE_DIR / sub / filename) if sub else (BASE_DIR / filename)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


@st.cache_resource(show_spinner=False)
def load_artifacts():
    paths = {
        "knn_pipeline.joblib": resolve_file("knn_pipeline.joblib", ["models", ""]),
        "rf_model.joblib": resolve_file("rf_model.joblib", ["models", ""]),
        "feature_columns.joblib": resolve_file("feature_columns.joblib", ["models", ""]),
        "inv_label_map.joblib": resolve_file("inv_label_map.joblib", ["models", ""]),
    }
    missing = [k for k, v in paths.items() if v is None]
    if missing:
        return None, missing
    return (
        joblib.load(paths["knn_pipeline.joblib"]),
        joblib.load(paths["rf_model.joblib"]),
        list(joblib.load(paths["feature_columns.joblib"])),
        joblib.load(paths["inv_label_map.joblib"]),
    ), []


@st.cache_data(show_spinner=False)
def load_optional_csv(filename: str) -> pd.DataFrame | None:
    path = resolve_file(filename, ["processed", "models", ""])
    if path is None:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def ensure_state(feature_columns: list[str]) -> None:
    for feat in feature_columns:
        if f"input_{feat}" not in st.session_state:
            st.session_state[f"input_{feat}"] = None


def apply_preset(feature_columns: list[str], preset: dict[str, float]) -> None:
    for feat in feature_columns:
        st.session_state[f"input_{feat}"] = float(preset.get(feat.lower(), preset.get(feat.upper(), 0.50)))


def reset_inputs(feature_columns: list[str]) -> None:
    for feat in feature_columns:
        st.session_state[f"input_{feat}"] = None


def predict_with_model(model, data_input: pd.DataFrame, inv_label_map: dict) -> dict:
    pred_code = int(model.predict(data_input)[0])
    pred_label = inv_label_map[pred_code]
    proba = model.predict_proba(data_input)[0] if hasattr(model, "predict_proba") else None
    prob_map = (
        {inv_label_map[i]: float(proba[i]) for i in range(len(proba)) if i in inv_label_map}
        if proba is not None
        else None
    )
    return {"code": pred_code, "label": pred_label, "proba": proba, "prob_map": prob_map}


def render_model_result(model_name: str, result: dict) -> None:
    labels_full = {"CYT": "Cytosol (CYT)", "NUC": "Nucleus (NUC)"}
    pred_code, pred_label, proba = result["code"], result["label"], result["proba"]
    is_nuc = str(pred_label).upper() == "NUC"
    card_cls = "pred-card pred-card-nuc" if is_nuc else "pred-card"
    badge_cls = "pred-badge pred-badge-nuc" if is_nuc else "pred-badge"
    prob_line = (
        f"Probabilitas <strong>{pred_label}</strong>: <strong>{proba[pred_code]:.1%}</strong>"
        if proba is not None
        else "Skor probabilitas tidak tersedia pada estimator ini."
    )
    html_box(
        f"<div class='{card_cls}'><div class='pred-tag'>{model_name}</div>"
        f"<span class='{badge_cls}'>{labels_full.get(pred_label, pred_label)}</span>"
        f"<div class='pred-prob'>{prob_line}</div></div>"
    )
    if result["prob_map"]:
        prob_df = pd.DataFrame(
            {"Kelas": list(result["prob_map"].keys()), "Probabilitas (%)": [round(v * 100, 2) for v in result["prob_map"].values()]}
        ).set_index("Kelas")
        st.bar_chart(prob_df, height=170, color=["#C84B31"])


apply_cute_warm_theme()

html_box(
    "<div class='hero-card'>"
    "<div class='badge-row'><span class='pill-butter'>Saccharomyces cerevisiae</span>"
    "<span class='pill-blush'>CYT vs NUC</span><span class='pill-butter'>KNN &amp; Random Forest</span></div>"
    "<div class='hero-title'>🧬 Yeast Protein Localization Predictor</div>"
    "<p class='hero-sub'>Prediksi lokasi subseluler protein <em>Saccharomyces cerevisiae</em> (<code>CYT</code> vs <code>NUC</code>) "
    "menggunakan <strong>KNN</strong> dan <strong>Random Forest</strong> berdasarkan 8 skor fitur sekuens protein.</p></div>"
)

loaded, missing_files = load_artifacts()
if missing_files:
    root_files = sorted([p.name for p in BASE_DIR.iterdir() if p.is_file()])
    st.error(f"File model belum ditemukan: **{', '.join(missing_files)}**. File terdeteksi: `{root_files}`.")
    st.caption("Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.")
    st.stop()

knn_model, rf_model, feature_columns, inv_label_map = loaded
ensure_state(feature_columns)

tab_pred, tab_eval, tab_guide = st.tabs(["Prediktor Utama", "Eksplorasi & Evaluasi Model", "Panduan Fitur"])

with tab_pred:
    with st.container(border=True):
        st.subheader("Input Skor Fitur Protein")
        st.caption("Lengkapi seluruh 8 fitur protein di bawah ini. Jika ada fitur yang dikosongkan, prediksi tidak akan dijalankan.")

        ctrl_l, ctrl_r = st.columns([1.25, 1.75])
        with ctrl_l:
            model_mode = st.selectbox(
                "Mode Model Prediksi",
                ["Bandingkan Keduanya (KNN & Random Forest)", "Random Forest", "KNN"],
                index=0,
            )
        with ctrl_r:
            html_box("<div style='height:1.72rem;'></div>")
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

        filled_count = sum(
            1 for f in feature_columns
            if st.session_state.get(f"input_{f}") is not None and np.isfinite(float(st.session_state.get(f"input_{f}")))
        )
        st.progress(filled_count / max(len(feature_columns), 1), text=f"Kelengkapan Input: {filled_count} / {len(feature_columns)} fitur terisi")

        cols = st.columns(2, gap="medium")
        values = {}
        for i, feat in enumerate(feature_columns):
            grp, title, desc = FEATURE_METADATA.get(feat.lower(), ("Fitur Sekuens", feat.upper(), "Skor atribut sekuens protein."))
            with cols[i % 2]:
                values[feat] = st.number_input(
                    f"{feat.upper()} (rentang: 0.00–1.00, acuan: 0.50)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    format="%.2f",
                    placeholder="Isi nilai 0.00 - 1.00",
                    help=f"{title} [{grp}]: {desc}",
                    key=f"input_{feat}",
                )

        submitted = st.button("Prediksi Lokasi Protein", type="primary")

    if submitted:
        missing_feats = [f.upper() for f, v in values.items() if v is None or (isinstance(v, float) and not np.isfinite(v))]
        out_range = [f"{f.upper()} ({v:.2f})" for f, v in values.items() if v is not None and np.isfinite(v) and (v < 0.0 or v > 1.0)]

        if missing_feats:
            st.error(f"Prediksi dibatalkan: ditemukan missing value pada fitur **{', '.join(missing_feats)}**. Harap isi seluruh 8 fitur terlebih dahulu.")
            st.stop()
        if out_range:
            st.warning(f"Prediksi dibatalkan: nilai di luar rentang 0.00–1.00 terdeteksi pada **{', '.join(out_range)}**.")
            st.stop()

        extreme_vals = [f"{f.upper()}={v:.2f}" for f, v in values.items() if v <= 0.02 or v >= 0.98]
        if extreme_vals:
            st.info(f"Catatan nilai batas ekstrem (mendekati 0.00 atau 1.00): {', '.join(extreme_vals)}.")

        data_input = pd.DataFrame([values], columns=feature_columns)

        with st.container(border=True):
            st.subheader("Hasil Prediksi")
            if model_mode == "Random Forest":
                render_model_result("Random Forest", predict_with_model(rf_model, data_input, inv_label_map))
            elif model_mode == "KNN":
                render_model_result("KNN", predict_with_model(knn_model, data_input, inv_label_map))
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
            st.bar_chart(profile_df, height=250, color=["#C84B31", "#D9822B"])

            with st.expander("Lihat Tabel Ringkasan Input"):
                st.dataframe(data_input, use_container_width=True)

with tab_eval:
    with st.container(border=True):
        st.subheader("Evaluasi & Visualisasi Model")
        st.caption("Ringkasan performa cross-validation, evaluasi uji, dan visualisasi dataset Yeast (CYT vs NUC).")

        for title, fname in [
            ("Hasil Evaluasi Lengkap", "hasil_evaluasi_lengkap.csv"),
            ("Hasil Cross-Validation Baseline", "hasil_cv_baseline.csv"),
            ("Feature Importance", "feature_importance.csv"),
        ]:
            df_opt = load_optional_csv(fname)
            if df_opt is not None:
                st.markdown(f"**{title}**")
                st.dataframe(df_opt, use_container_width=True, hide_index=True)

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
        found_figs = [(resolve_file(fn, ["figures", ""]), cap) for fn, cap in figure_specs]
        found_figs = [(p, c) for p, c in found_figs if p is not None]

        if found_figs:
            st.markdown("**Visualisasi Eksperimen**")
            for idx in range(0, len(found_figs), 2):
                fcols = st.columns(2, gap="medium")
                for offset, col in enumerate(fcols):
                    if idx + offset < len(found_figs):
                        img_p, img_c = found_figs[idx + offset]
                        with col:
                            st.image(str(img_p), caption=img_c, use_container_width=True)

with tab_guide:
    with st.container(border=True):
        st.subheader("Panduan Fitur & Kelas Lokalisasi Protein")
        st.caption("Seluruh atribut numerik berada pada skala ternormalisasi 0.00–1.00 dengan nilai acuan tengah 0.50.")

        g1, g2 = st.columns(2, gap="medium")
        with g1:
            st.info("**Cytosol (CYT)** — Cairan intraseluler tempat berlangsungnya berbagai jalur metabolisme dan sintesis protein seluler.")
        with g2:
            st.info("**Nucleus (NUC)** — Kompartemen inti sel bermembran yang menyimpan materi genetik dan mengatur ekspresi gen.")

        rows = []
        for feat in feature_columns:
            grp, title, desc = FEATURE_METADATA.get(feat.lower(), ("Fitur Sekuens", feat.upper(), "Skor atribut sekuens protein S. cerevisiae."))
            rows.append({"Kode Fitur": feat.upper(), "Kategori": grp, "Nama Atribut": title, "Deskripsi": desc, "Rentang / Acuan": "0.00–1.00 (Acuan: 0.50)"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

html_box(
    "<div class='disclaimer-box'>Catatan: Aplikasi ini ditujukan untuk demonstrasi pembelajaran data mining, bukan pengganti validasi eksperimental laboratorium.</div>"
)
