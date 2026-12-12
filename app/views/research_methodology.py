"""Page 8: Research & Methodology."""

from __future__ import annotations

import streamlit as st

from phishguard.config import ACADEMIC_META, UCI_DATASET_URL
from phishguard.data_loader import DATASET_ATTRIBUTION


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">AIC354 · Instructor: Fraz Aslam · Max Marks: 50</span>
            <h2>Research, Methodology &amp; <span class="pg-hl">Academic Attribution</span></h2>
            <p>Full documentation of experimental protocol, leakage defenses, dataset provenance, limitations, and AI usage acknowledgement.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Academic Project Metadata")
        st.markdown(
            f"""
            - **Project:** {ACADEMIC_META['project_name']}
            - **Course:** {ACADEMIC_META['course']}
            - **Instructor:** {ACADEMIC_META['instructor']}
            - **Maximum Marks:** {ACADEMIC_META['max_marks']}
            - **Project Type:** Individual ML Engineering & Research Project
            """
        )

        st.subheader("Dataset Attribution")
        st.markdown(
            f"""
            - **Dataset:** {DATASET_ATTRIBUTION['title']} (UCI ID `{DATASET_ATTRIBUTION['uci_id']}`)
            - **Authors:** {DATASET_ATTRIBUTION['authors']} ({DATASET_ATTRIBUTION['year']})
            - **DOI:** `{DATASET_ATTRIBUTION['doi']}`
            - **License:** {DATASET_ATTRIBUTION['license']}
            - **Official Source:** {UCI_DATASET_URL}
            - **Records:** {DATASET_ATTRIBUTION['expected_rows']:,} (`label=1`: Legitimate, `label=0`: Phishing)
            """
        )

    with c2:
        st.subheader("Experimental & Anti-Leakage Protocol")
        st.markdown(
            """
            1. **URL-Grouped Partitioning:** All 235,795 rows are split via `StratifiedGroupKFold` grouped by normalized URL into disjoint Train (~68.6%), Calibration (~11.4%), and Untouched Held-Out Test (~20.0% = 47,159 rows), preventing any of the 425 duplicate URLs from crossing splits.
            2. **Two-Pipeline Separation:**
               - **Pipeline A (Live URL Scanner):** Uses 19 deterministic features parsed directly from `URL` without network I/O or external lookup tables.
               - **Pipeline B (Offline Research Benchmark):** Uses 49 eligible numeric URL + webpage features (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`, and `URLSimilarityIndex` excluded).
            3. **Validation-Only Tuning:** Hyperparameters are tuned via `StratifiedKFold` inside `train_idx`. Calibration (`cal_idx`) is used strictly for conformal quantiles and isotonic calibration; `test_idx` is evaluated once.
            4. **Documented SVM Subsample:** RBF-SVM is trained on a deterministic stratified 25,000-row sample (`seed=42`) and evaluated on the full 47,159-row test set.
            """
        )

    st.divider()
    st.subheader("Known Limitations & Responsible Security Use")
    st.markdown(
        """
        - **Dataset Homepage Bias:** In UCI PhiUSIIL, many legitimate records are root homepages (`https://www.<domain>.<tld>`), whereas many phishing records contain deeper paths or queries. A benign deep URL (e.g., an e-commerce product link with query parameters) may receive a higher lexical risk score unless paired with webpage/reputation signals.
        - **No Live Network Inspection:** By design, the live URL scanner never fetches remote pages or follows redirects, eliminating SSRF/malware-execution risks at the cost of ignoring live DOM/TLS certificate signals.
        - **Exchangeability Limitation:** Split-conformal coverage guarantees hold under exchangeability; adversarial URL obfuscation or domain-shift campaigns can violate exchangeability and require periodic recalibration.
        """
    )

    st.subheader("AI Assistance Acknowledgement")
    st.info(
        "In accordance with academic integrity requirements for AIC354, AI coding assistance was used as an engineering "
        "copilot for structuring modular Python pipelines, plotting templates, and Streamlit UI layout. All dataset "
        "inspections, leakage discoveries, model trainings, conformal evaluations, SHAP analyses, and tests were executed "
        "and verified directly against the official UCI PhiUSIIL dataset."
    )
