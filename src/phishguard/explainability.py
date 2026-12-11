"""SHAP Explainable AI: global feature importance, local waterfall explanations, and faithfulness evaluation."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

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
from phishguard.modeling import load_saved_url_pipeline

logger = get_logger(__name__)


def _extract_phishing_shap_and_base(
    explainer: Any,
    raw_shap: Any,
    model_key: str,
) -> tuple[np.ndarray, float]:
    """Convert raw SHAP values into phishing-risk (Class 0) contributions.

    Convention across PhishGuard AI:
      Positive SHAP value -> pushes prediction TOWARD Phishing (Class 0, higher risk).
      Negative SHAP value -> pushes prediction TOWARD Legitimate (Class 1, lower risk).
    """
    arr = np.asarray(raw_shap)
    expected = explainer.expected_value

    if arr.ndim == 3:
        # e.g., RandomForest / DecisionTree: shape (n_samples, n_features, 2)
        shap_phish = arr[:, :, 0]
        base_val = float(np.asarray(expected).ravel()[0])
    elif isinstance(raw_shap, list) and len(raw_shap) == 2:
        shap_phish = np.asarray(raw_shap[0])
        base_val = float(np.asarray(expected).ravel()[0])
    else:
        # XGBoost / HistGB / LogisticRegression: positive values push toward class 1 (Legitimate)
        shap_phish = -arr
        base_val = -float(np.asarray(expected).ravel()[0])

    return shap_phish.astype(np.float64), base_val


def explain_url_instance(
    pipe: Any,
    model_key: str,
    x_row_df: pd.DataFrame,
    background_arr: np.ndarray,
) -> dict[str, Any]:
    """Compute genuine model-specific SHAP values for a single URL feature vector."""
    X_arr = x_row_df[URL_ONLY_FEATURES].to_numpy(dtype=np.float64)
    clf = pipe.named_steps["clf"]

    if "scaler" in pipe.named_steps:
        scaler = pipe.named_steps["scaler"]
        X_model = scaler.transform(X_arr)
        bg_model = scaler.transform(background_arr)
    else:
        X_model = X_arr
        bg_model = background_arr

    if model_key in ("xgboost", "gradient_boosting", "random_forest", "decision_tree"):
        explainer = shap.TreeExplainer(clf)
        raw_sv = explainer.shap_values(X_model)
    elif model_key == "logistic_regression":
        explainer = shap.LinearExplainer(clf, bg_model)
        raw_sv = explainer.shap_values(X_model)
    else:
        # SVM fallback using small background via KernelExplainer on probability of class 1
        bg_small = shap.kmeans(bg_model, 20) if len(bg_model) > 20 else bg_model
        explainer = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg_small)
        raw_sv = explainer.shap_values(X_model, nsamples=100, silent=True)

    shap_phish, base_val = _extract_phishing_shap_and_base(explainer, raw_sv, model_key)
    sv_row = shap_phish[0]

    contributions = []
    for idx, feat in enumerate(URL_ONLY_FEATURES):
        contributions.append(
            {
                "feature": feat,
                "value": float(X_arr[0, idx]),
                "shap_phishing": float(sv_row[idx]),
                "abs_shap": float(abs(sv_row[idx])),
                "direction": "Increases Phishing Risk" if sv_row[idx] >= 0 else "Supports Legitimate",
            }
        )
    contributions.sort(key=lambda d: d["abs_shap"], reverse=True)

    return {
        "model_key": model_key,
        "explainer_type": type(explainer).__name__,
        "base_value_phishing": base_val,
        "shap_sum": float(np.sum(sv_row)),
        "contributions": contributions,
        "shap_vector": sv_row,
    }


def plot_local_waterfall(
    contributions: list[dict[str, Any]],
    title: str,
    max_display: int = 12,
) -> plt.Figure:
    """Create a clean horizontal contribution bar/waterfall figure for an individual prediction."""
    top = list(reversed(contributions[:max_display]))
    labels = [f"{c['feature']} = {c['value']:.4g}" for c in top]
    vals = [c["shap_phishing"] for c in top]
    colors = ["#D64550" if v >= 0 else "#1F7A8C" for v in vals]

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    bars = ax.barh(labels, vals, color=colors, edgecolor="#222", linewidth=0.5)
    ax.axvline(0.0, color="#222", linewidth=0.9)
    for bar, v in zip(bars, vals):
        offset = 0.02 * (max(abs(min(vals)), abs(max(vals)), 0.1))
        ha = "left" if v >= 0 else "right"
        x_pos = v + offset if v >= 0 else v - offset
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax.set_xlabel("SHAP Contribution (+ Increases Phishing Risk, - Supports Legitimate)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def run_shap_analysis(model_key: str | None = None) -> dict[str, Any]:
    """Generate global & local SHAP analyses and faithfulness/consistency metrics for the selected model."""
    ensure_directories()
    if model_key is None:
        sel_path = METRICS_DIR / "model_selection_summary.json"
        if sel_path.exists():
            model_key = json.loads(sel_path.read_text(encoding="utf-8"))["url_only_best"]["model_key"]
        else:
            model_key = "xgboost"

    pipe, meta = load_saved_url_pipeline(model_key)
    df = load_raw_dataset()
    X_url = get_or_build_url_features(df)
    y_all = df[TARGET_COL].to_numpy(dtype=np.int64)
    splits = np.load(METRICS_DIR / "splits_indices.npz")
    train_idx = splits["train_idx"]
    test_idx = splits["test_idx"]

    rng = np.random.default_rng(RANDOM_STATE)
    bg_indices = rng.choice(train_idx, size=min(500, len(train_idx)), replace=False)
    eval_indices = rng.choice(test_idx, size=min(2000, len(test_idx)), replace=False)

    X_bg = X_url.iloc[bg_indices].to_numpy(dtype=np.float64)
    X_eval = X_url.iloc[eval_indices].to_numpy(dtype=np.float64)
    y_eval = y_all[eval_indices]

    # Save reproducible background data for Streamlit live explanations
    joblib.dump(X_bg, ADVANCED_MODELS_DIR / "shap_background.joblib")

    clf = pipe.named_steps["clf"]
    if "scaler" in pipe.named_steps:
        scaler = pipe.named_steps["scaler"]
        X_eval_m = scaler.transform(X_eval)
        X_bg_m = scaler.transform(X_bg)
    else:
        X_eval_m = X_eval
        X_bg_m = X_bg

    logger.info("Computing SHAP global explanations for %s on %d held-out samples...", model_key, len(X_eval))
    if model_key in ("xgboost", "gradient_boosting", "random_forest", "decision_tree"):
        explainer = shap.TreeExplainer(clf)
        raw_sv = explainer.shap_values(X_eval_m)
    elif model_key == "logistic_regression":
        explainer = shap.LinearExplainer(clf, X_bg_m)
        raw_sv = explainer.shap_values(X_eval_m)
    else:
        bg_small = shap.kmeans(X_bg_m, 20)
        explainer = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg_small)
        raw_sv = explainer.shap_values(X_eval_m[:300], nsamples=100)
        X_eval = X_eval[:300]
        X_eval_m = X_eval_m[:300]
        y_eval = y_eval[:300]

    shap_phish, base_val = _extract_phishing_shap_and_base(explainer, raw_sv, model_key)
    mean_abs_shap = np.mean(np.abs(shap_phish), axis=0)

    # Permutation importance on same held-out sample to verify explanation usefulness/alignment
    perm = permutation_importance(
        pipe, X_eval, y_eval, n_repeats=5, random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1
    )
    perm_imp = perm.importances_mean
    rank_corr, rank_p = spearmanr(mean_abs_shap, perm_imp)

    # Local consistency check: cosine similarity of SHAP vectors for nearest-neighbor same-class pairs
    X_norm = (X_eval - X_eval.mean(axis=0)) / (X_eval.std(axis=0) + 1e-8)
    pair_sims = []
    for i in range(min(150, len(X_eval))):
        same_cls = np.where((y_eval == y_eval[i]) & (np.arange(len(y_eval)) != i))[0]
        if len(same_cls) == 0:
            continue
        dists = np.linalg.norm(X_norm[same_cls] - X_norm[i], axis=1)
        nn = same_cls[int(np.argmin(dists))]
        v1, v2 = shap_phish[i], shap_phish[nn]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-12
        pair_sims.append(float(np.dot(v1, v2) / denom))

    # Global table
    global_df = pd.DataFrame(
        {
            "feature": URL_ONLY_FEATURES,
            "mean_abs_shap": mean_abs_shap,
            "mean_signed_shap_phishing": np.mean(shap_phish, axis=0),
            "permutation_importance_auc": perm_imp,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    global_df.to_csv(METRICS_DIR / "shap_global_importance.csv", index=False)

    # Plot 1: Global Mean |SHAP| Bar Chart
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    plot_df = global_df.sort_values("mean_abs_shap", ascending=True)
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#2B4C7E", edgecolor="#222", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Phishing Risk)")
    ax.set_title(f"SHAP Global Feature Importance ({meta.get('display_name', model_key)})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_global_bar.png")
    plt.close(fig)

    # Plot 2: SHAP Beeswarm Summary
    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(
        shap_phish,
        pd.DataFrame(X_eval, columns=URL_ONLY_FEATURES),
        show=False,
        max_display=19,
    )
    plt.title(f"SHAP Summary Beeswarm (+ Toward Phishing Risk) — {meta.get('display_name', model_key)}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_beeswarm.png", dpi=150)
    plt.close()

    # Plot 3 & 4: Local Waterfall Examples (1 Phishing, 1 Legitimate)
    probs_legit = pipe.predict_proba(X_eval)[:, 1]
    phish_candidates = np.where((y_eval == 0) & (probs_legit < 0.15))[0]
    legit_candidates = np.where((y_eval == 1) & (probs_legit > 0.85))[0]
    idx_p = int(phish_candidates[0]) if len(phish_candidates) else int(np.argmin(probs_legit))
    idx_l = int(legit_candidates[0]) if len(legit_candidates) else int(np.argmax(probs_legit))

    for tag, sample_pos, label_str in [
        ("phishing", idx_p, "Phishing Example"),
        ("legitimate", idx_l, "Legitimate Example"),
    ]:
        row_df = pd.DataFrame([X_eval[sample_pos]], columns=URL_ONLY_FEATURES)
        exp_res = explain_url_instance(pipe, model_key, row_df, X_bg)
        p_phish = 1.0 - float(probs_legit[sample_pos])
        fig_wf = plot_local_waterfall(
            exp_res["contributions"],
            f"SHAP Local Explanation ({label_str}) — Predicted Phishing Prob: {p_phish:.2%}",
        )
        fig_wf.savefig(FIGURES_DIR / f"shap_waterfall_{tag}.png")
        plt.close(fig_wf)

    eval_summary = {
        "model_key": model_key,
        "display_name": meta.get("display_name", model_key),
        "explainer_type": type(explainer).__name__,
        "background_samples": int(len(X_bg)),
        "eval_samples": int(len(X_eval)),
        "base_value_phishing": round(base_val, 6),
        "spearman_corr_vs_permutation_importance": round(float(rank_corr), 4),
        "spearman_p_value": float(rank_p),
        "nearest_neighbor_shap_cosine_similarity_mean": round(float(np.mean(pair_sims)), 4),
        "nearest_neighbor_shap_cosine_similarity_std": round(float(np.std(pair_sims)), 4),
        "top_5_features": global_df.head(5)["feature"].tolist(),
    }
    with open(METRICS_DIR / "shap_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    logger.info("SHAP evaluation complete: Spearman vs Permutation=%.4f, NN Cosine=%.4f", rank_corr, np.mean(pair_sims))
    return eval_summary


if __name__ == "__main__":
    run_shap_analysis()
