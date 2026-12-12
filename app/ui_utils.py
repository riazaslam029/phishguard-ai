"""Shared Streamlit caching, artifact loading, and ExamGuard-inspired Graph Notebook CSS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from phishguard.config import (
    ADVANCED_MODELS_DIR,
    FIGURES_DIR,
    HYBRID_MODELS_DIR,
    METRICS_DIR,
    URL_MODELS_DIR,
)
from phishguard.modeling import MODEL_DISPLAY_NAMES


def inject_custom_css() -> None:
    """Apply the ExamGuard Graph Notebook design system (pen navy, paper grid, margin red, highlighter)."""
    st.markdown(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400&family=Familjen+Grotesk:wght@600;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
        <style>
        :root {
            --bg: #ffffff;
            --surface: #ffffff;
            --surface-2: #f2f7fc;
            --ink: #172a46;
            --ink-2: #3c5072;
            --muted: #5a6a84;
            --line: #d6e8f5;
            --line-strong: #b3cbe2;
            --hl: #f7e64a;
            --hl-wash: rgba(247, 230, 74, 0.72);
            --margin: #e04f5f;
            --grid: #e3eff9;
            --ok: #1d7a46;
            --ok-soft: #e1f3e8;
            --warn: #9a5b06;
            --warn-soft: #fdf1d6;
            --danger: #c2343f;
            --danger-soft: #fce7e9;
        }

        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Atkinson Hyperlegible', system-ui, sans-serif;
            color: var(--ink);
            background-color: var(--bg);
            background-image:
                linear-gradient(var(--grid) 1px, transparent 1px),
                linear-gradient(90deg, var(--grid) 1px, transparent 1px);
            background-size: 24px 24px;
            background-position: -1px -1px;
        }

        [data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.88);
            backdrop-filter: blur(6px);
            border-bottom: 1.5px solid var(--line);
        }

        [data-testid="stSidebar"] {
            background-color: var(--surface-2);
            border-right: 2px solid var(--ink);
        }

        h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            font-family: 'Familjen Grotesk', system-ui, sans-serif !important;
            color: var(--ink) !important;
            letter-spacing: -0.02em;
        }

        code, pre, [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', ui-monospace, monospace !important;
            font-variant-numeric: tabular-nums;
        }

        /* Notebook Banner with Margin-Red Rule & Hard Offset Shadow */
        .pg-banner {
            position: relative;
            padding: 1.25rem 1.5rem 1.25rem 2.3rem;
            border-radius: 14px;
            background: #ffffff;
            color: var(--ink);
            margin-bottom: 1.25rem;
            border: 2px solid var(--ink);
            box-shadow: 5px 5px 0 var(--ink);
        }
        .pg-banner::before {
            content: '';
            position: absolute;
            top: 0;
            bottom: 0;
            left: 18px;
            width: 1.5px;
            background: var(--margin);
            opacity: 0.72;
        }
        .pg-banner h2 {
            margin: 0 0 0.35rem 0;
            font-family: 'Familjen Grotesk', system-ui, sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--ink);
        }
        .pg-banner p {
            margin: 0;
            color: var(--ink-2);
            font-size: 0.94rem;
        }
        .pg-eyebrow {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--margin);
            margin-bottom: 0.25rem;
        }
        .pg-hl {
            background-image: linear-gradient(transparent 56%, var(--hl-wash) 56%, var(--hl-wash) 93%, transparent 93%);
            padding: 0 0.16em;
            border-radius: 2px;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1.5px solid var(--line-strong);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 3px 3px 0 var(--line);
        }
        [data-testid="stMetricLabel"] {
            color: var(--muted) !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.75rem !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        /* Tactile Buttons */
        .stButton > button {
            border-radius: 10px !important;
            border: 1.5px solid var(--ink) !important;
            font-weight: 700 !important;
            box-shadow: 0 2px 0 var(--ink) !important;
            transition: transform 0.12s ease, box-shadow 0.12s ease !important;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 3px 0 var(--ink) !important;
        }
        .stButton > button[kind="primary"] {
            background-color: var(--hl) !important;
            color: var(--ink) !important;
        }

        /* Semantic Status Badges */
        .pg-badge-safe {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: var(--ok-soft);
            color: var(--ok);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.82rem;
            border: 1.5px solid var(--ok);
        }
        .pg-badge-risk {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: var(--danger-soft);
            color: var(--danger);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.82rem;
            border: 1.5px solid var(--danger);
        }
        .pg-badge-warn {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: var(--warn-soft);
            color: var(--warn);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.82rem;
            border: 1.5px solid var(--warn);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_json_report(filename: str) -> dict[str, Any] | list[Any]:
    path = METRICS_DIR / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv_report(filename: str) -> pd.DataFrame:
    path = METRICS_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_all_conformal_calibrators() -> dict[str, Any]:
    path = ADVANCED_MODELS_DIR / "conformal_calibrators_all.joblib"
    if path.exists():
        return joblib.load(path)
    single = ADVANCED_MODELS_DIR / "conformal_calibrator.joblib"
    if single.exists():
        obj = joblib.load(single)
        return {obj.model_key: obj}
    return {}


@st.cache_resource(show_spinner=False)
def load_test_probs_npz() -> dict[str, np.ndarray]:
    path = METRICS_DIR / "test_probs_url_only.npz"
    if not path.exists():
        return {}
    data = np.load(path)
    return {k: data[k] for k in data.files}


def get_available_url_models() -> list[str]:
    """Return model keys present on disk in URL_MODELS_DIR."""
    order = list(MODEL_DISPLAY_NAMES.keys())
    return [k for k in order if (URL_MODELS_DIR / f"{k}.joblib").exists()]


def get_available_hybrid_models() -> list[str]:
    """Return model keys present on disk in HYBRID_MODELS_DIR."""
    order = list(MODEL_DISPLAY_NAMES.keys())
    return [k for k in order if (HYBRID_MODELS_DIR / f"{k}.joblib").exists()]


def figure_path(filename: str) -> Path | None:
    p = FIGURES_DIR / filename
    return p if p.exists() else None
