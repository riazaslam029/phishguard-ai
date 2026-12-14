"""Page 3: Model Laboratory."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from phishguard.external_eval import evaluate_external_dataset
from ui_utils import figure_path, load_csv_report, load_json_report


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">Validation-Tuned · Untouched Held-Out Test (N=47,159)</span>
            <h2>Model Laboratory — <span class="pg-hl">Six-Algorithm Benchmark</span></h2>
            <p>All 6 models tuned via StratifiedKFold validation inside the training split and evaluated once on the identical held-out test set.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline_choice = st.radio(
        "Select Evaluation Pipeline",
        options=[
            "Pipeline A: URL-Only (Live Scanner — 19 Features)",
            "Pipeline B: Full-Feature Research Benchmark (Offline Only — 49 Features)",
            "Pipeline C: Hybrid Live Scanner (19 URL + 27 Safe HTML Features)",
        ],
        horizontal=True,
    )
    is_url = pipeline_choice.startswith("Pipeline A")
    is_hybrid = pipeline_choice.startswith("Pipeline C")
    tag = "url_only" if is_url else ("hybrid" if is_hybrid else "full_feature")

    if not is_url and not is_hybrid:
        st.warning(
            "**Offline Research Benchmark Notice:** Pipeline B uses webpage HTML/DOM features and corpus statistics "
            "from the UCI dataset. It is strictly for offline benchmarking and is **never** used for live URL scanning."
        )
    elif is_hybrid:
        st.info(
            "**Hybrid Live Pipeline (46 Features):** Combines the 19 deterministic URL features with 27 HTML features "
            "safely extractable via SSRF-protected static HTML parsing (`UrlLengthRT` and `DomainTitleMatchScore` excluded/honestly handled)."
        )

    df = load_csv_report(f"metrics_{tag}.csv")
    sel = load_json_report("model_selection_summary.json")

    if df.empty:
        st.info(f"Metrics for `{tag}` are not generated yet. Wait for or run `python -m phishguard.modeling`.")
        return

    df_sorted = df.sort_values("roc_auc", ascending=False)
    st.subheader("Held-Out Test Metrics Table")
    display_cols = [
        "display_name", "train_samples", "svm_subsampled", "cv_validation_roc_auc",
        "accuracy", "precision_phishing", "recall_phishing", "f1_phishing",
        "f1_macro", "roc_auc", "pr_auc_phishing", "brier_score", "train_seconds",
    ]
    st.dataframe(df_sorted[display_cols], hide_index=True, width="stretch")

    # Interactive metric bar chart
    metric_pick = st.selectbox(
        "Interactive Metric Comparison",
        options=["roc_auc", "pr_auc_phishing", "f1_phishing", "accuracy", "recall_phishing", "precision_phishing", "brier_score"],
        index=0,
    )
    fig_px = px.bar(
        df_sorted,
        x="display_name",
        y=metric_pick,
        color="display_name",
        text=df_sorted[metric_pick].map(lambda v: f"{v:.4f}"),
        title=f"{pipeline_choice} — {metric_pick}",
    )
    fig_px.update_layout(showlegend=False, xaxis_title="", yaxis_title=metric_pick)
    if metric_pick != "brier_score":
        ymin = max(0.0, float(df_sorted[metric_pick].min()) - 0.02)
        fig_px.update_yaxes(range=[ymin, 1.005])
    st.plotly_chart(fig_px, width="stretch")

    # Saved evaluation plots
    c1, c2 = st.columns(2)
    p_roc = figure_path(f"roc_pr_curves_{tag}.png")
    p_cm = figure_path(f"confusion_matrices_{tag}.png")
    with c1:
        if p_roc:
            st.image(str(p_roc), caption="ROC & Precision-Recall Curves (Held-Out Test)", width="stretch")
    with c2:
        if p_cm:
            st.image(str(p_cm), caption="2x3 Confusion Matrix Grid (Held-Out Test)", width="stretch")

    p_ab = figure_path("pipeline_a_vs_b_comparison.png")
    if p_ab:
        st.divider()
        st.subheader("Pipeline A (Live URL-Only) vs. Pipeline B (Offline Full-Feature)")
        st.image(str(p_ab), width="stretch")

    if sel:
        st.divider()
        st.subheader("Model Selection Rationale & Hyperparameters")
        key = "url_only_best" if is_url else ("hybrid_best" if is_hybrid else "full_feature_best")
        if key in sel:
            st.success(f"**Selected Champion ({tag}):** {sel[key]['display_name']} — {sel[key]['rationale']}")
        with st.expander("View Selected Best Hyperparameters per Algorithm"):
            st.dataframe(df_sorted[["display_name", "best_params", "cv_validation_roc_auc"]], hide_index=True, width="stretch")

    st.divider()
    with st.expander("External Out-of-Distribution CSV Benchmark (Non-UCI Validation)"):
        st.caption(
            "Upload an independently labeled CSV containing `url`, `label` (`0`=phishing, `1`=legitimate), "
            "`source`, and `collected_at` to evaluate generalization separately from the UCI PhiUSIIL benchmark."
        )
        ext_file = st.file_uploader("Upload external labeled CSV", type=["csv"], key="ext_eval_uploader")
        if ext_file is not None:
            try:
                ext_df = pd.read_csv(ext_file)
                ext_res = evaluate_external_dataset(ext_df, model_key="xgboost")
                st.json(ext_res)
            except Exception as exc:
                st.error(f"External evaluation failed: {exc}")
