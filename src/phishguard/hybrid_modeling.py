"""Hybrid 46-feature model training, calibration, and SHAP evaluation (saved in models/hybrid/).

Strictly preserves all existing models/url_only/, models/full_feature/, models/advanced/,
and historical benchmark metrics. Uses the exact same URL-grouped partitions (splits_indices.npz).
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from phishguard.config import (
    HYBRID_MODELS_DIR,
    METRICS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    ensure_directories,
)
from phishguard.conformal import ConformalCalibrator, _compute_ece, evaluate_conformal_grid
from phishguard.data_loader import load_raw_dataset
from phishguard.eda import get_or_build_url_features
from phishguard.explainability import _extract_phishing_shap_and_base
from phishguard.features import (
    FEATURE_DTYPES,
    HYBRID_FEATURES,
    HYBRID_UNAVAILABLE_FROM_HTML,
    HYBRID_WEBPAGE_FEATURES,
    URL_ONLY_FEATURES,
    validate_feature_schema,
)
from phishguard.logger import get_logger
from phishguard.modeling import MODEL_DISPLAY_NAMES, train_and_evaluate_pipeline
from phishguard.splitting import DatasetSplits, create_reproducible_splits

logger = get_logger(__name__)


def build_hybrid_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble the 46-feature Hybrid matrix (19 clean URL features + 27 static HTML features)."""
    X_url = get_or_build_url_features(df)
    X_web = df[HYBRID_WEBPAGE_FEATURES].copy()
    X_hybrid = pd.concat([X_url.reset_index(drop=True), X_web.reset_index(drop=True)], axis=1)
    X_hybrid = X_hybrid[HYBRID_FEATURES]
    validate_feature_schema(X_hybrid, HYBRID_FEATURES)
    return X_hybrid


def _load_or_create_splits(df: pd.DataFrame) -> DatasetSplits:
    splits_path = METRICS_DIR / "splits_indices.npz"
    if splits_path.exists():
        z = np.load(splits_path)
        return DatasetSplits(
            train_idx=z["train_idx"],
            cal_idx=z["cal_idx"],
            test_idx=z["test_idx"],
            svm_train_idx=z["svm_train_idx"],
        )
    return create_reproducible_splits(df)


def load_saved_hybrid_pipeline(model_key: str) -> tuple[Any, dict[str, Any]]:
    """Load a fitted 46-feature Hybrid Pipeline and its metadata JSON."""
    model_path = HYBRID_MODELS_DIR / f"{model_key}.joblib"
    meta_path = HYBRID_MODELS_DIR / f"{model_key}_metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Saved hybrid model not found: {model_path}")
    pipe = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return pipe, meta


def explain_hybrid_instance(
    pipe: Any,
    model_key: str,
    x_row_df: pd.DataFrame,
    background_arr: np.ndarray,
) -> dict[str, Any]:
    """Compute model-specific SHAP values using the exact 46-feature Hybrid schema."""
    validate_feature_schema(x_row_df, HYBRID_FEATURES)
    X_arr = x_row_df[HYBRID_FEATURES].to_numpy(dtype=np.float64)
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
        bg_small = shap.kmeans(bg_model, 20) if len(bg_model) > 20 else bg_model
        explainer = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg_small)
        raw_sv = explainer.shap_values(X_model, nsamples=100, silent=True)

    shap_phish, base_val = _extract_phishing_shap_and_base(explainer, raw_sv, model_key)
    sv_row = shap_phish[0]
    url_set = set(URL_ONLY_FEATURES)

    contributions = []
    for idx, feat in enumerate(HYBRID_FEATURES):
        contributions.append(
            {
                "feature": feat,
                "source": "URL" if feat in url_set else "Webpage HTML",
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
    }


def run_hybrid_training_and_calibration() -> dict[str, Any]:
    """Train all 6 Hybrid 46-feature models, calibrate conformal & isotonic on cal_idx, and run SHAP."""
    ensure_directories()
    df = load_raw_dataset()
    y_all = df[TARGET_COL].to_numpy(dtype=np.int64)
    splits = _load_or_create_splits(df)
    X_hybrid = build_hybrid_feature_matrix(df)

    # 1. Train & evaluate all 6 algorithms under models/hybrid/
    summary = train_and_evaluate_pipeline(
        pipeline_tag="hybrid",
        X_all=X_hybrid,
        y_all=y_all,
        feature_names=HYBRID_FEATURES,
        splits=splits,
        models_dir=HYBRID_MODELS_DIR,
        title_prefix="Pipeline C (Live Hybrid: 19 URL + 27 HTML Features)",
    )
    best_key = summary["best_model_key"]

    # Record Hybrid schema compatibility & excluded features in metadata
    compat_info = {
        "hybrid_feature_count": len(HYBRID_FEATURES),
        "url_feature_count": len(URL_ONLY_FEATURES),
        "webpage_feature_count": len(HYBRID_WEBPAGE_FEATURES),
        "hybrid_features": HYBRID_FEATURES,
        "excluded_from_49_feature_benchmark": HYBRID_UNAVAILABLE_FROM_HTML,
        "best_hybrid_model": best_key,
        "why_full_feature_models_not_reused": (
            "Saved models/full_feature/ require TLDLegitimateProb & URLCharProb (proprietary corpus lookup tables "
            "not distributed with the UCI CSV), Robots (/robots.txt fetch), and raw CSV URL offsets. "
            "Dedicated 46-feature Hybrid models are trained exclusively on reproducible URL + static HTML features."
        ),
    }
    with open(METRICS_DIR / "hybrid_compatibility.json", "w", encoding="utf-8") as f:
        json.dump(compat_info, f, indent=2)

    # 2. Dedicated Split-Conformal & Isotonic calibration on cal_idx ONLY
    X_cal = X_hybrid.iloc[splits.cal_idx].to_numpy(dtype=np.float64)
    y_cal = y_all[splits.cal_idx]
    X_test = X_hybrid.iloc[splits.test_idx].to_numpy(dtype=np.float64)
    y_test = y_all[splits.test_idx]

    from phishguard.conformal import ConformalCalibrator as _CalCls

    hybrid_cals: dict[str, ConformalCalibrator] = {}
    for mk in MODEL_DISPLAY_NAMES:
        pipe, _ = load_saved_hybrid_pipeline(mk)
        cal_p = pipe.predict_proba(X_cal)[:, 1]
        p_true = np.where(y_cal == 1, cal_p, 1.0 - cal_p)
        scores = 1.0 - p_true
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(1.0 - cal_p, (1 - y_cal).astype(np.float64))
        hybrid_cals[mk] = _CalCls(
            model_key=mk,
            cal_probs_legit=cal_p,
            cal_labels=y_cal,
            cal_nonconformity_scores=scores,
            cal_scores_phishing=scores[y_cal == 0],
            cal_scores_legitimate=scores[y_cal == 1],
            iso_calibrator=iso,
        )
    joblib.dump(hybrid_cals, HYBRID_MODELS_DIR / "conformal_calibrators_hybrid.joblib")

    best_pipe, best_meta = load_saved_hybrid_pipeline(best_key)
    best_test_p = best_pipe.predict_proba(X_test)[:, 1]
    best_cal = hybrid_cals[best_key]

    df_std = evaluate_conformal_grid(best_cal, best_test_p, y_test, mondrian=False)
    df_mon = evaluate_conformal_grid(best_cal, best_test_p, y_test, mondrian=True)
    pd.concat([df_std, df_mon], ignore_index=True).to_csv(
        METRICS_DIR / "hybrid_conformal_evaluation.csv", index=False
    )

    y_test_phish = (1 - y_test).astype(np.float64)
    raw_phish = 1.0 - best_test_p
    cal_phish = best_cal.predict_calibrated_phishing_prob(best_test_p)
    hybrid_cal_summary = {
        "model_key": best_key,
        "display_name": best_meta.get("display_name", best_key),
        "n_calibration": int(len(y_cal)),
        "n_test": int(len(y_test)),
        "brier_raw": round(float(brier_score_loss(y_test_phish, raw_phish)), 6),
        "brier_calibrated": round(float(brier_score_loss(y_test_phish, cal_phish)), 6),
        "ece_raw": round(_compute_ece(y_test_phish, raw_phish), 6),
        "ece_calibrated": round(_compute_ece(y_test_phish, cal_phish), 6),
        "default_alpha_0_05": df_std[df_std["alpha"] == 0.05].iloc[0].to_dict(),
    }
    with open(METRICS_DIR / "hybrid_calibration_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(hybrid_cal_summary, f, indent=2)

    # 3. Dedicated Hybrid SHAP background & global evaluation
    rng = np.random.default_rng(RANDOM_STATE)
    bg_idx = rng.choice(splits.train_idx, size=min(500, len(splits.train_idx)), replace=False)
    ev_idx = rng.choice(splits.test_idx, size=min(2000, len(splits.test_idx)), replace=False)
    X_bg = X_hybrid.iloc[bg_idx].to_numpy(dtype=np.float64)
    X_ev = X_hybrid.iloc[ev_idx].to_numpy(dtype=np.float64)
    y_ev = y_all[ev_idx]
    joblib.dump(X_bg, HYBRID_MODELS_DIR / "shap_background_hybrid.joblib")

    clf = best_pipe.named_steps["clf"]
    X_ev_m = best_pipe.named_steps["scaler"].transform(X_ev) if "scaler" in best_pipe.named_steps else X_ev
    explainer = shap.TreeExplainer(clf)
    raw_sv = explainer.shap_values(X_ev_m)
    shap_phish, base_val = _extract_phishing_shap_and_base(explainer, raw_sv, best_key)
    mean_abs = np.mean(np.abs(shap_phish), axis=0)
    perm = permutation_importance(
        best_pipe, X_ev, y_ev, n_repeats=3, random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1
    )
    rho, pval = spearmanr(mean_abs, perm.importances_mean)
    global_df = pd.DataFrame(
        {
            "feature": HYBRID_FEATURES,
            "source": ["URL" if f in set(URL_ONLY_FEATURES) else "Webpage HTML" for f in HYBRID_FEATURES],
            "mean_abs_shap": mean_abs,
            "mean_signed_shap_phishing": np.mean(shap_phish, axis=0),
            "permutation_importance_auc": perm.importances_mean,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    global_df.to_csv(METRICS_DIR / "hybrid_shap_global_importance.csv", index=False)

    with open(METRICS_DIR / "hybrid_shap_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_key": best_key,
                "display_name": best_meta.get("display_name", best_key),
                "explainer_type": type(explainer).__name__,
                "feature_count": len(HYBRID_FEATURES),
                "spearman_corr_vs_permutation_importance": round(float(rho), 4),
                "spearman_p_value": float(pval),
                "top_8_features": global_df.head(8)["feature"].tolist(),
            },
            f,
            indent=2,
        )

    logger.info("Hybrid 46-feature training, calibration, and SHAP evaluation complete.")
    return compat_info


if __name__ == "__main__":
    run_hybrid_training_and_calibration()
