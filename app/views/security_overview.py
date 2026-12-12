"""Page 1: Security Overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from phishguard.config import ACADEMIC_META
from phishguard.modeling import MODEL_DISPLAY_NAMES
from ui_utils import (
    get_available_url_models,
    load_csv_report,
    load_json_report,
)


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">AIC354 · Research Operations Console</span>
            <h2>PhishGuard AI — <span class="pg-hl">Security &amp; Reliability Overview</span></h2>
            <p>Two-Pipeline Architecture: Safe Deterministic URL Scanning + Offline Full-Feature Benchmark + SHAP + Split-Conformal + Isolation Forest.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    audit = load_json_report("dataset_audit.json")
    selection = load_json_report("model_selection_summary.json")
    cal_eval = load_json_report("calibration_evaluation.json")
    anom_eval = load_json_report("anomaly_evaluation.json")
    url_df = load_csv_report("metrics_url_only.csv")
    full_df = load_csv_report("metrics_full_feature.csv")

    col1, col2, col3, col4, col5 = st.columns(5)
    n_rows = audit.get("n_rows", 235795)
    col1.metric("UCI PhiUSIIL Records", f"{n_rows:,}", "0 Missing Values")

    if not url_df.empty:
        best_url = url_df.sort_values("roc_auc", ascending=False).iloc[0]
        col2.metric(
            "Pipeline A Best (URL-Only)",
            f"{best_url['roc_auc']:.4f} AUC",
            f"{best_url['display_name']} | Acc {best_url['accuracy']:.2%}",
        )
    else:
        col2.metric("Pipeline A (URL-Only)", "Pending", "Run modeling.py")

    if not full_df.empty:
        best_full = full_df.sort_values("roc_auc", ascending=False).iloc[0]
        col3.metric(
            "Pipeline B Best (Offline)",
            f"{best_full['roc_auc']:.4f} AUC",
            f"{best_full['display_name']} | Acc {best_full['accuracy']:.2%}",
        )
    else:
        col3.metric("Pipeline B (Offline)", "Pending", "Run modeling.py")

    if cal_eval and "default_alpha_0_05" in cal_eval:
        cov = cal_eval["default_alpha_0_05"]["empirical_coverage"]
        sing = cal_eval["default_alpha_0_05"]["singleton_rate"]
        col4.metric("Conformal Coverage (a=0.05)", f"{cov:.2%}", f"Singleton {sing:.2%}")
    else:
        col4.metric("Conformal Coverage", "Pending", "Run conformal.py")

    if anom_eval:
        col5.metric(
            "Anomaly Rate (Phish vs Legit)",
            f"{anom_eval.get('phishing_anomaly_rate', 0):.2%}",
            f"Legit Outlier {anom_eval.get('legitimate_anomaly_rate', 0):.2%}",
        )
    else:
        col5.metric("Isolation Forest", "Pending", "Run anomaly.py")

    st.divider()
    left, right = st.columns([1.25, 1.0])

    with left:
        st.subheader("Critical Two-Pipeline Architecture")
        st.info(
            "**Pipeline A — Live URL-Only Scanner (19 Deterministic Features)**\n\n"
            "Computes lexical & structural features strictly from the pasted URL string without "
            "fetching webpages, executing JavaScript, or making DNS/HTTP requests. Safe for live scanning."
        )
        st.warning(
            "**Pipeline B — Full-Feature Research Benchmark (49 Eligible Features)**\n\n"
            "Uses URL + webpage DOM features from the UCI dataset for **offline research benchmarking only**. "
            "`URLSimilarityIndex` (100.0 for 100% of legitimate rows) and raw identifiers (`FILENAME`, `URL`, "
            "`Domain`, `TLD`, `Title`) are strictly excluded to prevent target leakage."
        )

    with right:
        st.subheader("System & Artifact Readiness")
        avail_models = get_available_url_models()
        status_rows = [
            {"Component": "UCI PhiUSIIL Dataset (ID 967)", "Status": "Loaded" if audit else "Missing"},
            {"Component": "URL-Only Models Saved", "Status": f"{len(avail_models)} / 6 Fitted Pipelines"},
            {"Component": "Full-Feature Models Saved", "Status": f"{len(full_df)} / 6 Evaluated" if not full_df.empty else "Pending"},
            {"Component": "SHAP Explainability", "Status": "Ready" if load_json_report("shap_evaluation.json") else "Pending"},
            {"Component": "Split-Conformal Calibrator", "Status": "Ready" if cal_eval else "Pending"},
            {"Component": "Isolation Forest Detector", "Status": "Ready" if anom_eval else "Pending"},
        ]
        st.dataframe(pd.DataFrame(status_rows), hide_index=True, width="stretch")

    st.divider()
    if not url_df.empty:
        st.subheader("Pipeline A (URL-Only) Held-Out Test Leaderboard")
        show_cols = [
            "display_name", "accuracy", "precision_phishing", "recall_phishing",
            "f1_phishing", "roc_auc", "pr_auc_phishing", "brier_score", "train_seconds",
        ]
        st.dataframe(
            url_df[show_cols].sort_values("roc_auc", ascending=False),
            hide_index=True,
            width="stretch",
        )

    st.caption(
        f"{ACADEMIC_META['course']} | Instructor: {ACADEMIC_META['instructor']} | "
        f"Dataset: {ACADEMIC_META['dataset']} ({ACADEMIC_META['dataset_license']})"
    )
