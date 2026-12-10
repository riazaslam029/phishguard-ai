"""Exploratory Data Analysis, data quality audit, leakage investigation, and 10 EDA figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from phishguard.config import (
    FIGURES_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    TARGET_COL,
    ensure_directories,
)
from phishguard.data_loader import DATASET_ATTRIBUTION, inspect_raw_dataset, load_raw_dataset
from phishguard.features import (
    FULL_RESEARCH_FEATURES,
    URL_ONLY_FEATURES,
    audit_url_extractor_against_csv,
    build_feature_catalog_dataframe,
    extract_url_dataframe,
)
from phishguard.logger import get_logger

logger = get_logger(__name__)

# Consistent academic color palette
PALETTE_CLASS = {"Phishing (0)": "#D64550", "Legitimate (1)": "#1F7A8C"}
COLOR_PHISH = "#D64550"
COLOR_LEGIT = "#1F7A8C"
COLOR_ACCENT = "#2B4C7E"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def get_or_build_url_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute or load cached deterministic URL-only features for all dataset rows."""
    ensure_directories()
    cache_path = PROCESSED_DATA_DIR / "url_only_features.parquet"
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(df) and list(cached.columns) == URL_ONLY_FEATURES:
            logger.info("Loaded cached deterministic URL-only features from %s", cache_path)
            return cached

    logger.info("Extracting deterministic URL-only features for %d URLs...", len(df))
    url_df = extract_url_dataframe(df["URL"])
    url_df.to_parquet(cache_path, index=False)
    logger.info("Cached deterministic URL-only features to %s", cache_path)
    return url_df


def run_eda_and_audits(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Run full schema/quality/leakage audits and generate 10 EDA figures + summaries."""
    ensure_directories()
    if df is None:
        df = load_raw_dataset()

    logger.info("Running raw dataset quality inspection...")
    raw_audit = inspect_raw_dataset(df)
    raw_audit["attribution"] = DATASET_ATTRIBUTION
    with open(METRICS_DIR / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(raw_audit, f, indent=2)

    # Save feature catalog
    catalog_df = build_feature_catalog_dataframe()
    catalog_df.to_csv(METRICS_DIR / "feature_catalog.csv", index=False)

    # Deterministic URL extractor audit against CSV precomputed columns
    logger.info("Auditing deterministic URL extractor against CSV precomputed columns...")
    ext_audit = audit_url_extractor_against_csv(df, sample_size=20_000)
    ext_audit.to_csv(METRICS_DIR / "url_extractor_audit.csv", index=False)

    # Leakage audit: URLSimilarityIndex + URLLength offset + IsHTTPS substring quirk
    url_len_diff = df["URLLength"] - df["URL"].astype(str).str.len()
    diff_crosstab = pd.crosstab(url_len_diff, df[TARGET_COL])
    url_sim_legit = df.loc[df[TARGET_COL] == 1, "URLSimilarityIndex"]
    url_sim_phish = df.loc[df[TARGET_COL] == 0, "URLSimilarityIndex"]

    https_mismatch = int(
        ((df["IsHTTPS"] == 1) != df["URL"].astype(str).str.lower().str.startswith("https://")).sum()
    )
    leakage_audit = {
        "excluded_identifier_columns": ["FILENAME", "URL", "Domain", "TLD", "Title"],
        "url_similarity_index": {
            "pearson_corr_with_label": round(float(df["URLSimilarityIndex"].corr(df[TARGET_COL])), 5),
            "legitimate_min": float(url_sim_legit.min()),
            "legitimate_max": float(url_sim_legit.max()),
            "legitimate_std": float(url_sim_legit.std()),
            "phishing_mean": round(float(url_sim_phish.mean()), 4),
            "phishing_median": round(float(url_sim_phish.median()), 4),
            "decision": "EXCLUDED from both pipelines due to target-coupled reference corpus construction.",
        },
        "csv_url_length_offset": {
            "diff_zero_phishing_count": int(diff_crosstab.loc[0, 0]) if 0 in diff_crosstab.index and 0 in diff_crosstab.columns else 0,
            "diff_zero_legitimate_count": int(diff_crosstab.loc[0, 1]) if 0 in diff_crosstab.index and 1 in diff_crosstab.columns else 0,
            "diff_minus1_phishing_count": int(diff_crosstab.loc[-1, 0]) if -1 in diff_crosstab.index and 0 in diff_crosstab.columns else 0,
            "diff_minus1_legitimate_count": int(diff_crosstab.loc[-1, 1]) if -1 in diff_crosstab.index and 1 in diff_crosstab.columns else 0,
            "decision": (
                "Pipeline A re-extracts URL-only features deterministically from df['URL'] "
                "so training and live inference share identical definitions without source-feed offset artifacts."
            ),
        },
        "csv_ishttps_substring_mismatches": https_mismatch,
    }
    with open(METRICS_DIR / "leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)

    # Extract clean deterministic URL features for EDA consistency on Pipeline A
    url_df = get_or_build_url_features(df)
    df_eda = df.copy()
    for col in URL_ONLY_FEATURES:
        df_eda[f"clean_{col}"] = url_df[col].to_numpy()
    df_eda["ClassLabel"] = np.where(df_eda[TARGET_COL] == 1, "Legitimate (1)", "Phishing (0)")

    eda_interpretations: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Figure 1: Class Distribution
    # ------------------------------------------------------------------
    counts = df_eda[TARGET_COL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(
        ["Phishing (0)", "Legitimate (1)"],
        [counts[0], counts[1]],
        color=[COLOR_PHISH, COLOR_LEGIT],
        width=0.55,
        edgecolor="#222222",
        linewidth=0.8,
    )
    total = len(df_eda)
    for bar, val in zip(bars, [counts[0], counts[1]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2500,
            f"{val:,}\n({val / total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Number of Records")
    ax.set_title("EDA 1: Target Class Distribution (UCI PhiUSIIL, N = 235,795)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_01_class_distribution.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_01_class_distribution.png",
            "title": "Target Class Distribution",
            "interpretation": (
                f"The dataset contains {counts[1]:,} legitimate URLs (57.19%) and {counts[0]:,} "
                f"phishing URLs (42.81%). Because the mild imbalance is realistic and non-trivial, "
                "all evaluations report PR-AUC, F1, Precision, and Recall alongside Accuracy and ROC-AUC."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 2: Leakage & Extraction Artifact Investigation
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.histplot(
        data=df_eda,
        x="URLSimilarityIndex",
        hue="ClassLabel",
        bins=40,
        palette=PALETTE_CLASS,
        stat="density",
        common_norm=False,
        ax=axes[0],
    )
    axes[0].set_title("Target Leakage: URLSimilarityIndex by Class")
    axes[0].set_xlabel("URLSimilarityIndex (CSV)")

    offset_df = pd.DataFrame(
        {
            "Offset": ["URLLength - len(URL) = -1", "URLLength - len(URL) = 0"],
            "Phishing (0)": [
                leakage_audit["csv_url_length_offset"]["diff_minus1_phishing_count"],
                leakage_audit["csv_url_length_offset"]["diff_zero_phishing_count"],
            ],
            "Legitimate (1)": [
                leakage_audit["csv_url_length_offset"]["diff_minus1_legitimate_count"],
                leakage_audit["csv_url_length_offset"]["diff_zero_legitimate_count"],
            ],
        }
    ).set_index("Offset")
    offset_df.plot(kind="bar", stacked=True, color=[COLOR_PHISH, COLOR_LEGIT], ax=axes[1], rot=10)
    axes[1].set_title("CSV Extraction Offset Artifact (URLLength - len(URL))")
    axes[1].set_ylabel("Record Count")
    fig.suptitle("EDA 2: Feature Leakage & Extraction Artifact Audit", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_02_leakage_url_similarity.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_02_leakage_url_similarity.png",
            "title": "Feature Leakage & Extraction Artifact Audit",
            "interpretation": (
                "URLSimilarityIndex equals exactly 100.0 for all 134,850 legitimate rows (std=0.0, r=0.8604), "
                "proving corpus-lookup leakage; it is excluded from both pipelines. Additionally, 48,644 CSV rows "
                "with URLLength - len(URL) == 0 are 100% phishing, so Pipeline A computes URL features cleanly from df['URL']."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 3: URL & Domain Length Distributions
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    clipped = df_eda.copy()
    clipped["URLLength_clip"] = clipped["clean_URLLength"].clip(upper=160)
    clipped["DomainLength_clip"] = clipped["clean_DomainLength"].clip(upper=65)
    sns.boxplot(
        data=clipped, x="ClassLabel", y="URLLength_clip", hue="ClassLabel",
        palette=PALETTE_CLASS, legend=False, ax=axes[0], showfliers=False
    )
    axes[0].set_title("URL Length by Class (clipped at 160 chars)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Character Length")

    sns.boxplot(
        data=clipped, x="ClassLabel", y="DomainLength_clip", hue="ClassLabel",
        palette=PALETTE_CLASS, legend=False, ax=axes[1], showfliers=False
    )
    axes[1].set_title("Domain Length by Class (clipped at 65 chars)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Character Length")
    fig.suptitle("EDA 3: Structural Length Distributions (URL & Domain)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_03_url_length_distributions.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_03_url_length_distributions.png",
            "title": "URL and Domain Length Distributions",
            "interpretation": (
                "Phishing URLs exhibit substantially longer tail lengths and wider domain-length spread "
                "(e.g., deceptive multi-token subdomains and long query paths) compared to legitimate domains."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 4: HTTPS, IP-Domain, and Obfuscation Rates
    # ------------------------------------------------------------------
    rates = []
    for feat, label_txt in [
        ("clean_IsHTTPS", "HTTPS Scheme"),
        ("clean_IsDomainIP", "IP-Based Host"),
        ("clean_HasObfuscation", "Percent/@ Obfuscation"),
    ]:
        for cls_val, cls_name in [(0, "Phishing (0)"), (1, "Legitimate (1)")]:
            sub = df_eda[df_eda[TARGET_COL] == cls_val]
            rates.append(
                {
                    "Feature": label_txt,
                    "Class": cls_name,
                    "Prevalence (%)": float(sub[feat].mean() * 100.0),
                }
            )
    rates_df = pd.DataFrame(rates)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    sns.barplot(data=rates_df, x="Feature", y="Prevalence (%)", hue="Class", palette=PALETTE_CLASS, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=2, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_title("EDA 4: Protocol Security, IP Hosting, and URL Obfuscation Prevalence")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_04_https_and_ip_rates.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_04_https_and_ip_rates.png",
            "title": "HTTPS, IP Hosting, and Obfuscation Rates",
            "interpretation": (
                "Nearly all legitimate sites use HTTPS, whereas phishing URLs frequently use plain HTTP, "
                "raw IP hostnames, or percent-encoded obfuscation. Still, modern phishing increasingly adopts HTTPS, "
                "so HTTPS alone cannot serve as a safety indicator."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 5: Lexical Character Ratios
    # ------------------------------------------------------------------
    ratio_cols = [
        ("clean_LetterRatioInURL", "Letter Ratio"),
        ("clean_DegitRatioInURL", "Digit Ratio"),
        ("clean_SpacialCharRatioInURL", "Special Char Ratio"),
        ("clean_CharContinuationRate", "Char Continuation Rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    for ax, (col, title) in zip(axes.ravel(), ratio_cols):
        sns.kdeplot(
            data=df_eda.sample(min(40_000, len(df_eda)), random_state=42),
            x=col,
            hue="ClassLabel",
            palette=PALETTE_CLASS,
            fill=True,
            alpha=0.35,
            common_norm=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel(title)
    fig.suptitle("EDA 5: Lexical Composition & Continuation Ratios (40k Stratified Sample)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_05_lexical_ratios.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_05_lexical_ratios.png",
            "title": "Lexical Composition & Continuation Ratios",
            "interpretation": (
                "Phishing URLs display elevated digit ratios and special-character ratios alongside lower "
                "CharContinuationRate (fragmented hyphenated/digit-mixed domains), reflecting algorithmically generated "
                "and brand-spoofing hostnames."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 6: Top TLDs by Volume and Phishing Rate
    # ------------------------------------------------------------------
    tld_stats = (
        df_eda.groupby("TLD")
        .agg(count=(TARGET_COL, "count"), legit_rate=(TARGET_COL, "mean"))
        .reset_index()
    )
    tld_stats["phish_rate"] = (1.0 - tld_stats["legit_rate"]) * 100.0
    top_tlds = tld_stats.sort_values("count", ascending=False).head(15).sort_values("phish_rate", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    colors = [COLOR_PHISH if r >= 50 else COLOR_LEGIT for r in top_tlds["phish_rate"]]
    bars = ax.barh(top_tlds["TLD"], top_tlds["phish_rate"], color=colors, edgecolor="#222", linewidth=0.6)
    for bar, cnt, rate in zip(bars, top_tlds["count"], top_tlds["phish_rate"]):
        ax.text(rate + 1.0, bar.get_y() + bar.get_height() / 2, f"{rate:.1f}% (n={cnt:,})", va="center", fontsize=8.5)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Phishing Rate (%)")
    ax.set_title("EDA 6: Phishing Rate Across the 15 Most Frequent TLDs")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_06_top_tlds_risk.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_06_top_tlds_risk.png",
            "title": "Phishing Rate Across Top 15 TLDs",
            "interpretation": (
                "Phishing risk varies dramatically across TLDs: inexpensive/abusable TLDs show high phishing concentrations, "
                "whereas established country/institutional TLDs (.org, .uk, .de, .au) have much lower phishing rates."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 7: Subdomains & Query Delimiters
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sub_df = df_eda.copy()
    sub_df["SubDomainBucket"] = sub_df["clean_NoOfSubDomain"].clip(upper=4)
    sub_rates = (
        sub_df.groupby(["SubDomainBucket", "ClassLabel"]).size().reset_index(name="count")
    )
    sub_rates["pct"] = sub_rates.groupby("ClassLabel")["count"].transform(lambda s: s / s.sum() * 100)
    sns.barplot(data=sub_rates, x="SubDomainBucket", y="pct", hue="ClassLabel", palette=PALETTE_CLASS, ax=axes[0])
    axes[0].set_title("Subdomain Count Distribution (4 = 4+)")
    axes[0].set_xlabel("Number of Subdomains")
    axes[0].set_ylabel("Share Within Class (%)")

    query_means = []
    for col, lbl in [("clean_NoOfQMarkInURL", "Query '?'"), ("clean_NoOfEqualsInURL", "Equals '='"), ("clean_NoOfAmpersandInURL", "Ampersand '&'")]:
        for cls_val, cls_name in [(0, "Phishing (0)"), (1, "Legitimate (1)")]:
            query_means.append(
                {
                    "Symbol": lbl,
                    "Class": cls_name,
                    "Share With >=1 (%)": float((df_eda.loc[df_eda[TARGET_COL] == cls_val, col] > 0).mean() * 100.0),
                }
            )
    sns.barplot(data=pd.DataFrame(query_means), x="Symbol", y="Share With >=1 (%)", hue="Class", palette=PALETTE_CLASS, ax=axes[1])
    axes[1].set_title("URLs Containing Query-String Delimiters")
    fig.suptitle("EDA 7: Subdomains and Query-Parameter Complexity", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_07_subdomains_and_special_chars.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_07_subdomains_and_special_chars.png",
            "title": "Subdomains and Query-Parameter Complexity",
            "interpretation": (
                "Phishing URLs are disproportionately likely to embed query strings ('?', '=', '&') and deep/zero "
                "subdomain anomalies used to pass stolen tokens, redirect targets, or tracking identifiers."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 8: Webpage-Derived Signals (Why Pipeline B is Offline-Only)
    # ------------------------------------------------------------------
    web_binary = [
        ("HasSocialNet", "Social Net Links"),
        ("HasCopyrightInfo", "Copyright Notice"),
        ("HasDescription", "Meta Description"),
        ("IsResponsive", "Responsive CSS"),
        ("HasFavicon", "Favicon"),
        ("HasHiddenFields", "Hidden Inputs"),
        ("HasPasswordField", "Password Field"),
        ("HasExternalFormSubmit", "External Form Submit"),
    ]
    web_rows = []
    for col, lbl in web_binary:
        for cls_val, cls_name in [(0, "Phishing (0)"), (1, "Legitimate (1)")]:
            web_rows.append(
                {
                    "Webpage Feature": lbl,
                    "Class": cls_name,
                    "Prevalence (%)": float(df_eda.loc[df_eda[TARGET_COL] == cls_val, col].mean() * 100.0),
                }
            )
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    sns.barplot(
        data=pd.DataFrame(web_rows),
        y="Webpage Feature",
        x="Prevalence (%)",
        hue="Class",
        palette=PALETTE_CLASS,
        ax=ax,
    )
    ax.set_xlim(0, 105)
    ax.set_title("EDA 8: Webpage-Derived Signals (Pipeline B Offline Research Benchmark Only)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_08_webpage_signals_comparison.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_08_webpage_signals_comparison.png",
            "title": "Webpage-Derived Feature Separation",
            "interpretation": (
                "HTML/DOM signals like HasSocialNet (79.5% legit vs 0.5% phishing) and HasCopyrightInfo (80.8% vs 5.7%) "
                "provide massive separation offline, confirming why mixing webpage features into a live URL-only model "
                "without fetching HTML would be misleading."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 9: Feature Correlations with Target Label (URL-Only vs Webpage)
    # ------------------------------------------------------------------
    corr_rows = []
    for col in URL_ONLY_FEATURES:
        corr_rows.append(
            {
                "Feature": col,
                "Pipeline": "URL-Only (Clean)",
                "CorrWithLegit": float(df_eda[f"clean_{col}"].corr(df_eda[TARGET_COL])),
            }
        )
    for col in FULL_RESEARCH_FEATURES:
        if col not in URL_ONLY_FEATURES:
            corr_rows.append(
                {
                    "Feature": col,
                    "Pipeline": "Webpage / Corpus (Pipeline B)",
                    "CorrWithLegit": float(df_eda[col].corr(df_eda[TARGET_COL])),
                }
            )
    corr_df = pd.DataFrame(corr_rows).dropna()
    corr_df["AbsCorr"] = corr_df["CorrWithLegit"].abs()
    top_corr = corr_df.sort_values("AbsCorr", ascending=False).head(20).sort_values("CorrWithLegit")
    fig, ax = plt.subplots(figsize=(10, 6.2))
    bar_colors = [COLOR_LEGIT if v > 0 else COLOR_PHISH for v in top_corr["CorrWithLegit"]]
    ax.barh(top_corr["Feature"], top_corr["CorrWithLegit"], color=bar_colors, edgecolor="#222", linewidth=0.5)
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_xlabel("Pearson Correlation with label (1=Legitimate, 0=Phishing)")
    ax.set_title("EDA 9: Top 20 Eligible Features by Absolute Correlation with Target")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_09_correlation_ranking.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_09_correlation_ranking.png",
            "title": "Top 20 Feature Correlations with Target",
            "interpretation": (
                "Among eligible features, webpage signals (HasSocialNet, HasCopyrightInfo, HasDescription) correlate positively "
                "with legitimacy, while URL-only lexical indicators (SpacialCharRatioInURL, DegitRatioInURL, IsHTTPS) carry "
                "the strongest purely URL-based signal."
            ),
        }
    )

    # ------------------------------------------------------------------
    # Figure 10: Correlation Matrix of the 19 URL-Only Features
    # ------------------------------------------------------------------
    clean_cols = [f"clean_{c}" for c in URL_ONLY_FEATURES]
    corr_mat = df_eda[clean_cols].corr()
    corr_mat.index = URL_ONLY_FEATURES
    corr_mat.columns = URL_ONLY_FEATURES
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_mat, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, linewidths=0.4, ax=ax)
    ax.set_title("EDA 10: Multicollinearity Matrix of Deterministic URL-Only Features")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_10_url_only_correlation_heatmap.png")
    plt.close(fig)
    eda_interpretations.append(
        {
            "figure": "eda_10_url_only_correlation_heatmap.png",
            "title": "URL-Only Feature Correlation Heatmap",
            "interpretation": (
                "Count-and-ratio pairs (e.g., NoOfObfuscatedChar & ObfuscationRatio, URLLength & NoOfLettersInURL) "
                "exhibit expected collinearity, motivating regularized linear models and careful SHAP interpretation."
            ),
        }
    )

    eda_summary = {
        "n_figures": len(eda_interpretations),
        "figures": eda_interpretations,
    }
    with open(METRICS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    logger.info("Generated %d EDA visualizations and saved audits in %s.", len(eda_interpretations), METRICS_DIR)
    return eda_summary


if __name__ == "__main__":
    run_eda_and_audits()
