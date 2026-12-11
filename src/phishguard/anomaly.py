"""Isolation Forest structural URL anomaly detection (separate from phishing classification)."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phishguard.config import (
    ADVANCED_MODELS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    ensure_directories,
)
from phishguard.data_loader import load_raw_dataset
from phishguard.eda import get_or_build_url_features
from phishguard.features import URL_ONLY_FEATURES
from phishguard.logger import get_logger

logger = get_logger(__name__)


def compute_anomaly_score(iso_pipe: Pipeline, X_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous anomaly score (higher = more anomalous) and boolean anomaly flag."""
    # decision_function > 0 means normal, < 0 means anomaly
    raw_df = iso_pipe.decision_function(X_arr)
    anomaly_score = -raw_df
    is_anomaly = iso_pipe.predict(X_arr) == -1
    return anomaly_score, is_anomaly


def run_anomaly_detection(contamination: float = 0.05) -> dict[str, Any]:
    """Train Isolation Forest on URL-only training features and evaluate on held-out test set."""
    ensure_directories()
    df = load_raw_dataset()
    X_url = get_or_build_url_features(df)
    y_all = df[TARGET_COL].to_numpy(dtype=np.int64)
    splits = np.load(METRICS_DIR / "splits_indices.npz")
    train_idx = splits["train_idx"]
    test_idx = splits["test_idx"]

    X_train = X_url.iloc[train_idx].to_numpy(dtype=np.float64)
    X_test = X_url.iloc[test_idx].to_numpy(dtype=np.float64)
    y_test = y_all[test_idx]

    logger.info("Fitting Isolation Forest (contamination=%.2f, n_train=%d)...", contamination, len(X_train))
    iso_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "iso",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    max_samples=min(20_000, len(X_train)),
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    iso_pipe.fit(X_train)
    joblib.dump(iso_pipe, ADVANCED_MODELS_DIR / "isolation_forest.joblib")

    scores_test, is_anom_test = compute_anomaly_score(iso_pipe, X_test)

    phish_mask = y_test == 0
    legit_mask = y_test == 1
    anom_rate_overall = float(np.mean(is_anom_test))
    anom_rate_phish = float(np.mean(is_anom_test[phish_mask]))
    anom_rate_legit = float(np.mean(is_anom_test[legit_mask]))

    # Quadrant counts: Normal vs Anomalous x Phishing vs Legitimate
    quadrants = {
        "normal_legitimate": int(np.sum((~is_anom_test) & legit_mask)),
        "anomalous_legitimate": int(np.sum(is_anom_test & legit_mask)),
        "normal_phishing": int(np.sum((~is_anom_test) & phish_mask)),
        "anomalous_phishing": int(np.sum(is_anom_test & phish_mask)),
    }

    # Plot 1: Anomaly score distributions by class
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.hist(scores_test[legit_mask], bins=50, density=True, alpha=0.55, color="#1F7A8C", label="Legitimate (1)")
    ax.hist(scores_test[phish_mask], bins=50, density=True, alpha=0.55, color="#D64550", label="Phishing (0)")
    ax.axvline(0.0, color="#222", linestyle="--", lw=1.2, label="Anomaly Threshold (score = 0)")
    ax.set_xlabel("Isolation Forest Anomaly Score (-decision_function; higher = more unusual)")
    ax.set_ylabel("Density")
    ax.set_title("Isolation Forest Structural Anomaly Scores (Held-Out Test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "anomaly_score_distribution.png")
    plt.close(fig)

    # Plot 2: Quadrant chart emphasizing Anomaly != Phishing
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    q_labels = [
        "Normal &\nLegitimate",
        "Anomalous &\nLegitimate",
        "Normal &\nPhishing",
        "Anomalous &\nPhishing",
    ]
    q_vals = [
        quadrants["normal_legitimate"],
        quadrants["anomalous_legitimate"],
        quadrants["normal_phishing"],
        quadrants["anomalous_phishing"],
    ]
    q_colors = ["#1F7A8C", "#E09F3E", "#C86D51", "#D64550"]
    bars = ax.bar(q_labels, q_vals, color=q_colors, edgecolor="#222", linewidth=0.7)
    for bar, val in zip(bars, q_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 400,
            f"{val:,}\n({val / len(y_test) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0, max(q_vals) * 1.18)
    ax.set_ylabel("Held-Out Test URLs")
    ax.set_title("Anomaly vs. Phishing Quadrants (Outlier Structure != Malicious Intent)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "anomaly_vs_phishing_quadrants.png")
    plt.close(fig)

    summary = {
        "contamination": contamination,
        "feature_count": len(URL_ONLY_FEATURES),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "overall_anomaly_rate": round(anom_rate_overall, 4),
        "phishing_anomaly_rate": round(anom_rate_phish, 4),
        "legitimate_anomaly_rate": round(anom_rate_legit, 4),
        "mean_anomaly_score_phishing": round(float(np.mean(scores_test[phish_mask])), 4),
        "mean_anomaly_score_legitimate": round(float(np.mean(scores_test[legit_mask])), 4),
        "quadrants": quadrants,
        "interpretation": (
            "Isolation Forest identifies structurally unusual URLs (e.g., extreme lengths, heavy percent-encoding, "
            "atypical digit/special-character densities). An anomalous URL may still be legitimate (e.g., long CDN "
            "or cloud tracking URLs), while many lookalike phishing URLs appear structurally normal."
        ),
    }
    with open(METRICS_DIR / "anomaly_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Isolation Forest evaluation complete: phishing anomaly rate=%.2f%%, legit anomaly rate=%.2f%%",
        anom_rate_phish * 100,
        anom_rate_legit * 100,
    )
    return summary


if __name__ == "__main__":
    run_anomaly_detection()
