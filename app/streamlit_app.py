"""PhishGuard AI — Multi-Page Streamlit Application Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure app/ and src/ are importable when launched from any working directory
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(APP_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ui_utils import inject_custom_css
from views import (
    dataset_explorer,
    explainable_ai,
    model_laboratory,
    reliability_center,
    research_methodology,
    security_overview,
    threat_intelligence,
    url_scanner,
)

st.set_page_config(
    page_title="PhishGuard AI | AIC354 ML Project",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

PAGES = {
    "1. Security Overview": security_overview.render,
    "2. URL Scanner": url_scanner.render,
    "3. Model Laboratory": model_laboratory.render,
    "4. Explainable AI": explainable_ai.render,
    "5. Reliability Center": reliability_center.render,
    "6. Dataset Explorer": dataset_explorer.render,
    "7. Threat Intelligence / Anomaly Analysis": threat_intelligence.render,
    "8. Research & Methodology": research_methodology.render,
}

with st.sidebar:
    st.title("PhishGuard AI")
    st.caption("Intelligent Phishing URL & Website Detection System")
    st.divider()
    selected_page = st.radio("Navigation", options=list(PAGES.keys()))
    st.divider()
    st.markdown(
        "**Course:** AIC354 — ML Fundamentals\n\n"
        "**Instructor:** Fraz Aslam\n\n"
        "**Dataset:** UCI PhiUSIIL (ID 967)\n\n"
        "**Safety Mode:** Offline Lexical Parsing Only (No Live Fetching)"
    )

PAGES[selected_page]()
