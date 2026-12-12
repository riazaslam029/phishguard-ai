"""Page 6: Dataset Explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui_utils import figure_path, load_csv_report, load_json_report


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">UCI ID 967 · 235,795 Records · 56 Columns</span>
            <h2>Dataset Explorer — <span class="pg-hl">Audit, Leakage &amp; 10 EDA Plots</span></h2>
            <p>Complete schema, data-quality checks, extraction-artifact investigation, and 56-column feature catalog.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    audit = load_json_report("dataset_audit.json")
    leak = load_json_report("leakage_audit.json")
    eda_sum = load_json_report("eda_summary.json")
    catalog = load_csv_report("feature_catalog.csv")
    ext_audit = load_csv_report("url_extractor_audit.csv")

    if not audit:
        st.info("Dataset audit not generated yet. Run `python -m phishguard.eda`.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original Records", f"{audit['n_rows']:,}", f"{audit['n_cols']} Columns")
    c2.metric("Legitimate (label=1)", f"{audit['class_counts']['1']:,}", f"{audit['class_percentages']['1']:.2f}%")
    c3.metric("Phishing (label=0)", f"{audit['class_counts']['0']:,}", f"{audit['class_percentages']['0']:.2f}%")
    c4.metric("Missing / Full Dups", f"{audit['missing_total']} / {audit['duplicate_full_rows']}", f"Dup URLs: {audit['duplicate_urls']}")

    tab1, tab2, tab3 = st.tabs(["10 EDA Visualizations", "Leakage & Quality Audit", "56-Feature Catalog"])

    with tab1:
        figs = eda_sum.get("figures", []) if eda_sum else []
        for i in range(0, len(figs), 2):
            cols = st.columns(2)
            for col, item in zip(cols, figs[i : i + 2]):
                with col:
                    p = figure_path(item["figure"])
                    if p:
                        st.image(str(p), caption=item["title"], width="stretch")
                    st.caption(item["interpretation"])

    with tab2:
        st.subheader("Target Leakage & Extraction Offset Findings")
        if leak:
            us = leak["url_similarity_index"]
            st.error(
                f"**URLSimilarityIndex Leakage:** Legitimate min={us['legitimate_min']}, max={us['legitimate_max']}, "
                f"std={us['legitimate_std']} (Pearson r={us['pearson_corr_with_label']}). "
                f"Decision: {us['decision']}"
            )
            off = leak["csv_url_length_offset"]
            st.warning(
                f"**CSV URLLength Offset Artifact:** `URLLength - len(URL) == 0` occurs in "
                f"{off['diff_zero_phishing_count']:,} phishing rows vs {off['diff_zero_legitimate_count']} legitimate rows! "
                f"CSV `IsHTTPS` also shows {leak['csv_ishttps_substring_mismatches']} substring-match mismatches. "
                f"Decision: {off['decision']}"
            )
        if not ext_audit.empty:
            st.subheader("Deterministic URL Extractor Agreement vs. Raw CSV Columns (20k Sample)")
            st.dataframe(ext_audit, hide_index=True, width="stretch")

        st.subheader("Raw Dataset Column Audit")
        st.dataframe(pd.DataFrame(audit["columns"]), hide_index=True, width="stretch")

    with tab3:
        if not catalog.empty:
            cat_filter = st.multiselect(
                "Filter by Category",
                options=sorted(catalog["category"].unique().tolist()),
                default=sorted(catalog["category"].unique().tolist()),
            )
            filtered = catalog[catalog["category"].isin(cat_filter)]
            st.dataframe(filtered, hide_index=True, width="stretch", height=520)
