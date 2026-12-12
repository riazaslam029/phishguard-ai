"""Page 4: Explainable AI (SHAP)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from phishguard.explainability import explain_url_instance, plot_local_waterfall
from phishguard.features import URL_ONLY_FEATURES
from phishguard.modeling import MODEL_DISPLAY_NAMES, load_saved_url_pipeline
from phishguard.config import ADVANCED_MODELS_DIR
import joblib
import numpy as np

from ui_utils import figure_path, get_available_url_models, load_csv_report, load_json_report


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">Model-Specific Attribution · Faithfulness Verified</span>
            <h2>Explainable AI (<span class="pg-hl">SHAP</span>)</h2>
            <p>TreeExplainer &amp; LinearExplainer global rankings, local waterfall explanations, and permutation/consistency verification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    shap_eval = load_json_report("shap_evaluation.json")
    shap_global = load_csv_report("shap_global_importance.csv")

    if not shap_eval or shap_global.empty:
        st.info("SHAP artifacts not yet generated. Run `python -m phishguard.explainability` after model training.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Explained Model", shap_eval["display_name"], shap_eval["explainer_type"])
    c2.metric("Spearman vs Permutation", f"{shap_eval['spearman_corr_vs_permutation_importance']:.4f}", f"p={shap_eval['spearman_p_value']:.2e}")
    c3.metric("NN SHAP Cosine Consistency", f"{shap_eval['nearest_neighbor_shap_cosine_similarity_mean']:.4f}", f"std={shap_eval['nearest_neighbor_shap_cosine_similarity_std']:.4f}")
    c4.metric("Background / Eval Samples", f"{shap_eval['background_samples']} / {shap_eval['eval_samples']}", "Held-Out Test")

    st.divider()
    col_l, col_r = st.columns(2)
    p_bar = figure_path("shap_global_bar.png")
    p_bee = figure_path("shap_beeswarm.png")
    with col_l:
        if p_bar:
            st.image(str(p_bar), caption="Global Mean |SHAP| Importance", width="stretch")
    with col_r:
        if p_bee:
            st.image(str(p_bee), caption="SHAP Summary Beeswarm (+ Increases Phishing Risk)", width="stretch")

    st.subheader("Global SHAP Importance vs. Permutation Importance")
    fig = px.scatter(
        shap_global,
        x="mean_abs_shap",
        y="permutation_importance_auc",
        text="feature",
        color="mean_signed_shap_phishing",
        color_continuous_scale="RdBu_r",
        title="Faithfulness Check: Global Mean |SHAP| vs. Held-Out ROC-AUC Permutation Importance",
    )
    fig.update_traces(textposition="top center", marker=dict(size=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(shap_global, hide_index=True, width="stretch")

    st.divider()
    st.subheader("Example Local Waterfall Explanations (Held-Out Test Cases)")
    wc1, wc2 = st.columns(2)
    p_wp = figure_path("shap_waterfall_phishing.png")
    p_wl = figure_path("shap_waterfall_legitimate.png")
    with wc1:
        if p_wp:
            st.image(str(p_wp), caption="Phishing Test URL — Positive Drivers", width="stretch")
    with wc2:
        if p_wl:
            st.image(str(p_wl), caption="Legitimate Test URL — Protective Drivers", width="stretch")

    st.divider()
    st.subheader("Interactive Feature-Vector What-If SHAP Simulator")
    avail = get_available_url_models()
    if avail and (ADVANCED_MODELS_DIR / "shap_background.joblib").exists():
        bg = joblib.load(ADVANCED_MODELS_DIR / "shap_background.joblib")
        sim_model = st.selectbox(
            "Model for What-If Explanation",
            options=[m for m in avail if m != "svm"],
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        )
        sc1, sc2, sc3, sc4 = st.columns(4)
        u_len = sc1.slider("URLLength", 10, 200, 45)
        is_https = sc2.selectbox("IsHTTPS", [1, 0], index=1)
        is_ip = sc3.selectbox("IsDomainIP", [0, 1], index=0)
        n_other = sc4.slider("NoOfOtherSpecialCharsInURL", 0, 25, 4)

        row = dict(zip(URL_ONLY_FEATURES, np.median(bg, axis=0)))
        row["URLLength"] = float(u_len)
        row["IsHTTPS"] = float(is_https)
        row["IsDomainIP"] = float(is_ip)
        row["NoOfOtherSpecialCharsInURL"] = float(n_other)
        row["SpacialCharRatioInURL"] = float(n_other) / max(1.0, float(u_len))

        pipe, _ = load_saved_url_pipeline(sim_model)
        row_df = pd.DataFrame([row], columns=URL_ONLY_FEATURES)
        exp = explain_url_instance(pipe, sim_model, row_df, bg)
        fig_sim = plot_local_waterfall(exp["contributions"], f"What-If SHAP ({MODEL_DISPLAY_NAMES[sim_model]})")
        st.pyplot(fig_sim, width="stretch", clear_figure=True)
        plt.close(fig_sim)
