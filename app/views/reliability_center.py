"""Page 5: Reliability Center (Split-Conformal Prediction & Probability Calibration)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from phishguard.conformal import evaluate_conformal_grid
from phishguard.modeling import MODEL_DISPLAY_NAMES
from ui_utils import (
    figure_path,
    load_all_conformal_calibrators,
    load_csv_report,
    load_json_report,
    load_test_probs_npz,
)


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">Disjoint Calibration Split (N=26,948) · Finite-Sample Sets</span>
            <h2>Reliability Center — <span class="pg-hl">Split-Conformal &amp; Calibration</span></h2>
            <p>Marginal &amp; Mondrian class-conditional prediction sets paired with Isotonic 0–100 risk calibration.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cal_eval = load_json_report("calibration_evaluation.json")
    conf_df = load_csv_report("conformal_evaluation.csv")
    cals = load_all_conformal_calibrators()
    test_npz = load_test_probs_npz()

    if not cal_eval or conf_df.empty:
        st.info("Conformal & calibration results not yet generated. Run `python -m phishguard.conformal`.")
        return

    st.subheader("Interactive Split-Conformal Evaluator (Live on 47,159 Held-Out Test URLs)")
    avail_cals = [k for k in MODEL_DISPLAY_NAMES if k in cals and k in test_npz]

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.4, 1.0])
    with ctrl1:
        sel_model = st.selectbox(
            "Select Model",
            options=avail_cals if avail_cals else [cal_eval["model_key"]],
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        )
    with ctrl2:
        alpha = st.slider("Significance Level (alpha)", 0.01, 0.25, 0.05, 0.01)
    with ctrl3:
        mondrian = st.checkbox("Mondrian (Class-Conditional)", value=False)

    if sel_model in cals and sel_model in test_npz and "y_test" in test_npz:
        live_df = evaluate_conformal_grid(
            cals[sel_model],
            test_npz[sel_model],
            test_npz["y_test"],
            alphas=[float(alpha)],
            mondrian=bool(mondrian),
        )
        r = live_df.iloc[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Target Coverage (1 - alpha)", f"{r['target_coverage']:.2%}")
        m2.metric("Empirical Test Coverage", f"{r['empirical_coverage']:.2%}", f"Phish: {r['phishing_class_coverage']:.2%}")
        m3.metric("Average Set Size", f"{r['avg_set_size']:.4f}")
        m4.metric("Singleton Prediction Rate", f"{r['singleton_rate']:.2%}")
        m5.metric("Ambiguous {0,1} / Empty {}", f"{r['ambiguous_rate']:.2%} / {r['empty_rate']:.2%}")

    st.divider()
    c1, c2 = st.columns(2)
    p_cov = figure_path("conformal_coverage_curve.png")
    p_sz = figure_path("conformal_set_sizes.png")
    with c1:
        if p_cov:
            st.image(str(p_cov), caption="Empirical vs. Target Coverage Across Significance Levels", width="stretch")
    with c2:
        if p_sz:
            st.image(str(p_sz), caption="Singleton vs. Ambiguous vs. Empty Set Composition", width="stretch")

    st.divider()
    st.subheader("Isotonic Probability Calibration & 0-100 Risk Score Validation")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Calibration Split Size", f"{cal_eval['n_calibration']:,}")
    k2.metric("Held-Out Test Size", f"{cal_eval['n_test']:,}")
    k3.metric("Brier Score (Raw -> Calibrated)", f"{cal_eval['brier_calibrated']:.5f}", f"Raw: {cal_eval['brier_raw']:.5f}")
    k4.metric("ECE (Raw -> Calibrated)", f"{cal_eval['ece_calibrated']:.5f}", f"Raw: {cal_eval['ece_raw']:.5f}")

    p_rel = figure_path("probability_calibration_curve.png")
    if p_rel:
        st.image(str(p_rel), caption="Reliability Curve (Raw Classifier vs. Isotonic Calibration)", width="stretch")

    with st.expander("Full Evaluated Conformal Grid (Standard & Mondrian)"):
        st.dataframe(conf_df, hide_index=True, width="stretch")

    st.warning(
        "**Mathematical Assumptions & Limitations (Exchangeability & Distribution Shift):**\n\n"
        "- A raw classifier probability is **never** a guaranteed confidence value.\n"
        "- Split-conformal coverage guarantees $\\mathbb{P}(Y_{\\text{new}} \\in C_\\alpha(X_{\\text{new}})) \\ge 1 - \\alpha$ "
        "**only under exchangeability** between the calibration set and deployment inputs.\n"
        "- Under distribution shift (e.g., novel phishing kits, URL shorteners, or non-homepage legitimate deep links), "
        "empirical coverage can drop below $1 - \\alpha$, requiring periodic recalibration."
    )
