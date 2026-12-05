from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman & Tema Warm Editorial / Cozy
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


def render_html(html_str: str) -> None:
    if hasattr(st, "html"):
        st.html(html_str)
    else:
        st.markdown(html_str, unsafe_allow_html=True)


def inject_theme() -> None:
    css = (
        "<style>"
        "@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');"
        ".stApp {"
        "  background: linear-gradient(180deg, #FAF3E6 0%, #F5E9D3 100%);"
        "  color: #3B2314;"
        "  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;"
        "}"
        ".block-container {"
        "  padding-top: 2rem;"
        "  padding-bottom: 3rem;"
        "  max-width: 1080px;"
        "}"
        "h1, h2, h3, .hero-title, .pred-class-badge {"
        "  font-family: 'Fraunces', Georgia, serif !important;"
        "  color: #3B2314;"
        "}"
        "p, label, span, div, caption, .stMarkdown {"
        "  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;"
        "}"
        ".hero-card {"
        "  background: #FFFDF9;"
        "  border: 2px solid #EAD8C0;"
        "  border-left: 6px solid #C84B31;"
        "  border-radius: 18px;"
        "  padding: 1.5rem 1.75rem;"
        "  margin-bottom: 1.25rem;"
        "  box-shadow: 0 8px 22px rgba(59, 35, 20, 0.06);"
        "}"
        ".badge-row {"
        "  display: flex;"
        "  flex-wrap: wrap;"
        "  gap: 0.45rem;"
        "  margin-bottom: 0.75rem;"
        "}"
        ".pill-butter {"
        "  background: #FCE38A;"
        "  color: #3B2314;"
        "  border: 1px solid #E8C55A;"
        "  padding: 0.24rem 0.7rem;"
        "  border-radius: 999px;"
        "  font-size: 0.78rem;"
        "  font-weight: 700;"
        "}"
        ".pill-blush {"
        "  background: #FAD4DC;"
        "  color: #3B2314;"
        "  border: 1px solid #F2B5C2;"
        "  padding: 0.24rem 0.7rem;"
        "  border-radius: 999px;"
        "  font-size: 0.78rem;"
        "  font-weight: 700;"
        "}"
        ".hero-title {"
        "  font-size: 1.85rem;"
        "  font-weight: 700;"
        "  color: #3B2314;"
        "  margin: 0 0 0.35rem 0;"
        "  letter-spacing: -0.015em;"
        "}"
        ".hero-subtitle {"
        "  font-size: 0.96rem;"
        "  color: #6E4E37;"
        "  margin: 0;"
        "  line-height: 1.55;"
        "}"
        "div[data-testid=\"stVerticalBlockBorderWrapper\"] {"
        "  background-color: #FFFDF9;"
        "  border: 1.5px solid #EAD8C0 !important;"
        "  border-radius: 16px !important;"
        "  box-shadow: 0 6px 16px rgba(59, 35, 20, 0.05);"
        "}"
        ".pred-card {"
        "  background: #FFFDF9;"
        "  border: 1.5px solid #EAD8C0;"
        "  border-left: 6px solid #D9822B;"
        "  border-radius: 14px;"
        "  padding: 1.15rem 1.25rem;"
        "  margin-bottom: 0.65rem;"
        "  box-shadow: 0 4px 12px rgba(59, 35, 20, 0.05);"
        "}"
        ".pred-card-nuc {"
        "  border-left-color: #C84B31;"
        "}"
        ".pred-model-tag {"
        "  font-size: 0.76rem;"
        "  font-weight: 700;"
        "  text-transform: uppercase;"
        "  letter-spacing: 0.05em;"
        "  color: #6E4E37;"
        "  margin-bottom: 0.3rem;"
        "}"
        ".pred-class-badge {"
        "  display: inline-block;"
        "  padding: 0.28rem 0.8rem;"
        "  border-radius: 10px;"
        "  font-size: 1.08rem;"
        "  font-weight: 700;"
        "  background: #FCE38A;"
        "  color: #3B2314;"
        "  border: 1px solid #E6C14F;"
        "}"
        ".pred-class-badge-nuc {"
        "  background: #FAD4DC;"
        "  color: #A63A23;"
        "  border: 1px solid #EEAEBC;"
