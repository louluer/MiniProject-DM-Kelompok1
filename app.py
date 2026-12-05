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


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-cream: #FAF3E6;
            --bg-butter: #FFF8E7;
            --surface-card: #FFFDF9;
            --ink-espresso: #3B2314;
            --ink-cocoa: #6E4E37;
            --accent-rust: #C84B31;
            --accent-rust-dark: #A63A23;
            --accent-caramel: #D9822B;
            --accent-blush: #FAD4DC;
            --accent-butter: #FCE38A;
            --border-warm: #EAD8C0;
        }

        .stApp {
            background: linear-gradient(180deg, #FAF3E6 0%, #F5E9D3 100%);
            color: var(--ink-espresso);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }

        h1, h2, h3, .hero-title, .pred-class-badge {
            font-family: 'Fraunces', Georgia, serif !important;
            color: var(--ink-espresso);
        }
        p, label, span, div, caption, .stMarkdown {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Hero Header */
        .hero-card {
            background: var(--surface-card);
            border: 2px solid var(--border-warm);
            border-left: 6px solid var(--accent-rust);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 22px rgba(59, 35, 20, 0.06);
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.75rem;
        }
        .pill-butter {
            background: var(--accent-butter);
            color: var(--ink-espresso);
            border: 1px solid #E8C55A;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .pill-blush {
            background: var(--accent-blush);
            color: var(--ink-espresso);
            border: 1px solid #F2B5C2;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--ink-espresso);
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.015em;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: var(--ink-cocoa);
            margin: 0;
            line-height: 1.55;
        }

        /* Native Container Cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--surface-card);
            border: 1.5px solid var(--border-warm) !important;
            border-radius: 16px !important;
            box-shadow: 0 6px 16px rgba(59, 35, 20, 0.05);
        }

        /* Result Cards */
        .pred-card {
            background: var(--surface-card);
            border: 1.5px solid var(--border-warm);
            border-left: 6px solid var(--accent-caramel);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 4px 12px rgba(59, 35, 20, 0.05);
        }
        .pred-card-nuc {
            border-left-color: var(--accent-rust);
        }
        .pred-model-tag {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color:
