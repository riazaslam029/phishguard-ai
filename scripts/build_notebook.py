"""Programmatically construct the reproducible research notebook for PhishGuard AI."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "phishguard_research_workflow.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# PhishGuard AI — Intelligent Phishing URL and Website Detection System

**Course:** AIC354 — Machine Learning Fundamentals  
**Instructor:** Fraz Aslam  
**Maximum Marks:** 50  
**Dataset:** Official UCI PhiUSIIL Phishing URL (Website) Dataset (ID `967`, CC BY 4.0)  

---

## Executive Summary & Critical Two-Pipeline Design

This notebook demonstrates the complete, reproducible machine learning research workflow for **PhishGuard AI**:
1. **Data Preservation & Integrity Audit:** Load the untouched 235,795-record UCI PhiUSIIL dataset (`label=1` Legitimate, `label=0` Phishing), check missing values, duplicates, cardinality, and feature leakage.
2. **Leakage & Extraction-Artifact Discovery:** Identify `URLSimilarityIndex` target-coupled leakage (`100.0` for 100% of legitimate records) and CSV extraction quirks (`URLLength - len(URL)` source-feed offset).
3. **Two-Pipeline Separation:**
   - **Pipeline A (Live URL-Only Scanner):** 19 deterministic lexical/structural features parsed directly from raw `URL` strings without network I/O.
   - **Pipeline B (Offline Full-Feature Research Benchmark):** 49 eligible numeric URL + webpage features (explicitly separated from live scanning).
4. **Six-Algorithm Benchmarking:** Logistic Regression, Decision Tree, Random Forest, RBF-SVM (documented 25k stratified subsample), Gradient Boosting (HistGB), and XGBoost — tuned via validation inside `train_idx` and evaluated once on an untouched URL-grouped held-out test set (`N = 47,159`).
5. **Advanced Reliability & Transparency:** Model-specific SHAP explanations + faithfulness checks, Split-Conformal prediction sets + Isotonic 0–100 risk calibration, and Isolation Forest structural anomaly analysis."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishguard.config import FIGURES_DIR, METRICS_DIR, RANDOM_STATE
from phishguard.data_loader import DATASET_ATTRIBUTION, inspect_raw_dataset, load_raw_dataset
from phishguard.features import (
    FULL_RESEARCH_FEATURES,
    URL_ONLY_FEATURES,
    audit_url_extractor_against_csv,
    build_feature_catalog_dataframe,
    extract_url_features,
    validate_url,
)

print("Project Root:", PROJECT_ROOT)
print("Random State:", RANDOM_STATE)
print("Dataset Attribution:", json.dumps(DATASET_ATTRIBUTION, indent=2))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Dataset Loading, Schema Audit & Feature Leakage Investigation"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """df = load_raw_dataset()
audit = inspect_raw_dataset(df)
print(f"Shape: {audit['n_rows']:,} rows x {audit['n_cols']} columns")
print("Class Distribution:", audit["class_counts"], audit["class_percentages"])
print("Missing Values:", audit["missing_total"])
print("Duplicate Full Rows:", audit["duplicate_full_rows"], "| Duplicate URLs:", audit["duplicate_urls"])

leak_audit = json.loads((METRICS_DIR / "leakage_audit.json").read_text(encoding="utf-8"))
print("\\nLeakage Audit Summary:")
print(json.dumps(leak_audit, indent=2))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """catalog = build_feature_catalog_dataframe()
print("Feature Category Breakdown:")
print(catalog["category"].value_counts())
catalog.head(15)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Exploratory Data Analysis (10 Generated Figures & Interpretations)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """eda_summary = json.loads((METRICS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
for item in eda_summary["figures"]:
    print(f"### {item['title']} ({item['figure']})")
    print(item["interpretation"])
    display(Image(filename=str(FIGURES_DIR / item["figure"]), width=780))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Deterministic URL-Only Feature Extractor Verification"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """ext_audit = pd.read_csv(METRICS_DIR / "url_extractor_audit.csv")
display(ext_audit)

sample_urls = [
    "https://www.southbankmosaics.com",
    "http://198.98.58.123/login.php?user=admin&verify=1",
    "javascript:alert(1)",
]
for u in sample_urls:
    v = validate_url(u)
    print(f"URL: {u} -> valid={v.is_valid} | error={v.error_message}")
    if v.is_valid:
        print("  Extracted:", extract_url_features(v.normalized_url))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. Two-Pipeline Six-Algorithm Benchmarking (Untouched Held-Out Test Set)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """metrics_url = pd.read_csv(METRICS_DIR / "metrics_url_only.csv").sort_values("roc_auc", ascending=False)
metrics_full = pd.read_csv(METRICS_DIR / "metrics_full_feature.csv").sort_values("roc_auc", ascending=False)

cols = ["display_name", "train_samples", "svm_subsampled", "accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "roc_auc", "pr_auc_phishing", "brier_score"]
print("=== Pipeline A: URL-Only Live Scanner (19 Deterministic Features) ===")
display(metrics_url[cols])

print("=== Pipeline B: Full-Feature Offline Research Benchmark (49 Eligible Features) ===")
display(metrics_full[cols])

for fig_name in [
    "model_comparison_url_only.png",
    "roc_pr_curves_url_only.png",
    "confusion_matrices_url_only.png",
    "pipeline_a_vs_b_comparison.png",
]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=820))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Advanced Feature 1 — SHAP Explainable AI & Faithfulness Evaluation"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """shap_eval = json.loads((METRICS_DIR / "shap_evaluation.json").read_text(encoding="utf-8"))
print(json.dumps(shap_eval, indent=2))
display(pd.read_csv(METRICS_DIR / "shap_global_importance.csv").head(10))

for fig_name in ["shap_global_bar.png", "shap_beeswarm.png", "shap_waterfall_phishing.png", "shap_waterfall_legitimate.png"]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=780))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 6. Advanced Feature 2 — Split-Conformal Prediction & Probability Calibration"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """cal_eval = json.loads((METRICS_DIR / "calibration_evaluation.json").read_text(encoding="utf-8"))
print(json.dumps(cal_eval, indent=2))
display(pd.read_csv(METRICS_DIR / "conformal_evaluation.csv"))

for fig_name in ["conformal_coverage_curve.png", "conformal_set_sizes.png", "probability_calibration_curve.png"]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=780))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 7. Isolation Forest Structural Anomaly Detection (Anomaly != Phishing)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """anom_eval = json.loads((METRICS_DIR / "anomaly_evaluation.json").read_text(encoding="utf-8"))
print(json.dumps(anom_eval, indent=2))

for fig_name in ["anomaly_score_distribution.png", "anomaly_vs_phishing_quadrants.png"]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=780))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 8. End-to-End Safe Live URL Inference Demonstration"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from phishguard.inference import scan_url

for test_url in [
    "https://www.southbankmosaics.com",
    "http://43.134.167.94/servicelogin?passive=1209600&continue=https://accounts.google.com/",
    "https://srkacha.duckdns.org/opp/gov%20tele/my-gov/restore/?session=99812&verify=1",
]:
    res = scan_url(test_url, model_key="xgboost", alpha=0.05)
    print(
        f"URL: {test_url}\\n"
        f"  -> Prediction: {res.predicted_class_name} | Risk Score: {res.risk_score_0_100:.1f}/100 ({res.risk_tier})\\n"
        f"  -> Conformal Set (alpha=0.05): {res.conformal_set_label} ({res.conformal_status})\\n"
        f"  -> Anomaly Score: {res.anomaly_score:+.4f} (Outlier={res.is_structural_anomaly})\\n"
        f"  -> Top 3 SHAP Drivers: {[(c['feature'], round(c['shap_phishing'], 3)) for c in res.shap_explanation['contributions'][:3]]}\\n"
    )"""
        )
    )

    nb["cells"] = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Wrote notebook to {NB_PATH}")
    return NB_PATH


if __name__ == "__main__":
    build_notebook()
