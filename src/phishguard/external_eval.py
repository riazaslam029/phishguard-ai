"""Independent external evaluation framework (strictly separated from UCI PhiUSIIL benchmark)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from phishguard.config import EXTERNAL_DATA_DIR, METRICS_DIR, RAW_DATASET_PATH, ensure_directories
from phishguard.conformal import _compute_ece
from phishguard.features import URL_ONLY_FEATURES, extract_url_dataframe, validate_url
from phishguard.logger import get_logger
from phishguard.modeling import load_saved_url_pipeline, predict_url_features

logger = get_logger(__name__)

REQUIRED_EXTERNAL_COLS = ("url", "label", "source", "collection_date")


def categorize_url_structure(url: str) -> str:
    """Classify a URL into structural generalization buckets without implying maliciousness."""
    parsed = urlparse(url)
    path = (parsed.path or "").strip("/")
    query = parsed.query or ""
    if len(url) >= 100:
        return "long_url"
    if len(query) >= 15 or query.count("&") >= 2:
        return "query_heavy"
    if not path:
        return "root_domain"
    depth = path.count("/") + 1
    if depth == 1:
        return "shallow_path"
    return "deep_path"


def _safe_binary_eval(y_true: np.ndarray, p_legit: np.ndarray) -> dict[str, Any]:
    y_pred = (p_legit >= 0.5).astype(np.int64)
    p_phish = 1.0 - p_legit
    y_phish = 1 - y_true
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tp_p, fn_p = int(cm[0, 0]), int(cm[0, 1])
    fp_p, tn_p = int(cm[1, 0]), int(cm[1, 1])

    has_both = len(np.unique(y_true)) == 2
    return {
        "n_samples": int(len(y_true)),
        "n_phishing": int(np.sum(y_true == 0)),
        "n_legitimate": int(np.sum(y_true == 1)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision_phishing": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "recall_phishing": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "f1_phishing": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "false_positive_rate_legit": round(float(fp_p / max(1, fp_p + tn_p)), 6),
        "false_negative_rate_phish": round(float(fn_p / max(1, tp_p + fn_p)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, p_legit)), 6) if has_both else None,
        "pr_auc_phishing": round(float(average_precision_score(y_phish, p_phish)), 6) if has_both else None,
        "brier_score": round(float(brier_score_loss(y_phish.astype(np.float64), p_phish)), 6),
        "ece": round(_compute_ece(y_phish.astype(np.float64), p_phish), 6),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_external_dataset(
    external_csv_path: Path,
    model_key: str = "xgboost",
    uci_csv_path: Path = RAW_DATASET_PATH,
    save_report: bool = True,
) -> dict[str, Any]:
    """Evaluate a saved URL-only model on an independently collected external dataset.

    Enforces strict deduplication against UCI PhiUSIIL, logs provenance/exclusions,
    and reports sliced generalization metrics across URL structures & categories.
    Never modifies UCI benchmark files or trains on external records.
    """
    ensure_directories()
    if not external_csv_path.exists():
        raise FileNotFoundError(
            f"External evaluation CSV not found at {external_csv_path}. "
            "Supply an independently labeled CSV matching data/external/external_template.csv."
        )

    df_ext = pd.read_csv(external_csv_path)
    missing_cols = [c for c in REQUIRED_EXTERNAL_COLS if c not in df_ext.columns]
    if missing_cols:
        raise ValueError(f"External CSV missing required columns: {missing_cols}")

    exclusions = {"invalid_syntax": 0, "invalid_label": 0, "duplicate_within_external": 0, "overlap_with_uci": 0}

    # Load UCI URLs for deduplication if raw dataset is present
    uci_urls: set[str] = set()
    if uci_csv_path.exists():
        uci_df = pd.read_csv(uci_csv_path, usecols=["URL"])
        uci_urls = set(uci_df["URL"].astype(str).str.strip().str.lower())

    valid_rows = []
    seen_ext_urls: set[str] = set()
    for _, row in df_ext.iterrows():
        raw_u = str(row["url"]).strip()
        val = validate_url(raw_u)
        if not val.is_valid:
            exclusions["invalid_syntax"] += 1
            continue
        try:
            lbl = int(row["label"])
        except (TypeError, ValueError):
            exclusions["invalid_label"] += 1
            continue
        if lbl not in (0, 1):
            exclusions["invalid_label"] += 1
            continue
        norm_key = val.normalized_url.lower()
        if norm_key in seen_ext_urls:
            exclusions["duplicate_within_external"] += 1
            continue
        if norm_key in uci_urls:
            exclusions["overlap_with_uci"] += 1
            continue
        seen_ext_urls.add(norm_key)
        valid_rows.append(
            {
                "url": val.normalized_url,
                "label": lbl,
                "source": str(row["source"]),
                "collection_date": str(row["collection_date"]),
                "category": str(row["category"]) if "category" in df_ext.columns and pd.notna(row.get("category")) else "unspecified",
                "structure_bucket": categorize_url_structure(val.normalized_url),
            }
        )

    if not valid_rows:
        raise ValueError("No valid, non-overlapping external records remain after deduplication.")

    clean_df = pd.DataFrame(valid_rows)
    X_ext = extract_url_dataframe(clean_df["url"])
    pipe, meta = load_saved_url_pipeline(model_key)
    p_legit = predict_url_features(pipe, X_ext)
    y_true = clean_df["label"].to_numpy(dtype=np.int64)

    overall = _safe_binary_eval(y_true, p_legit)

    by_structure: dict[str, Any] = {}
    for bucket, grp in clean_df.groupby("structure_bucket"):
        idx = grp.index.to_numpy()
        by_structure[str(bucket)] = _safe_binary_eval(y_true[idx], p_legit[idx])

    by_category: dict[str, Any] = {}
    for cat, grp in clean_df.groupby("category"):
        idx = grp.index.to_numpy()
        by_category[str(cat)] = _safe_binary_eval(y_true[idx], p_legit[idx])

    report = {
        "evaluation_type": "external_independent",
        "model_key": model_key,
        "display_name": meta.get("display_name", model_key),
        "input_rows": int(len(df_ext)),
        "evaluated_rows": int(len(clean_df)),
        "exclusions": exclusions,
        "sources": sorted(clean_df["source"].unique().tolist()),
        "collection_dates": sorted(clean_df["collection_date"].unique().tolist()),
        "overall": overall,
        "by_url_structure": by_structure,
        "by_website_category": by_category,
    }

    if save_report:
        out_path = METRICS_DIR / f"external_evaluation_{model_key}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info("Saved external evaluation report to %s", out_path)

    return report
