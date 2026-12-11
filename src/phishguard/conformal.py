"""Split-conformal classification, probability calibration, and 0-100 risk scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from phishguard.config import (
    ADVANCED_MODELS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    TARGET_COL,
    ensure_directories,
)
from phishguard.data_loader import load_raw_dataset
from phishguard.eda import get_or_build_url_features
from phishguard.features import URL_ONLY_FEATURES
from phishguard.logger import get_logger
from phishguard.modeling import load_saved_url_pipeline

logger = get_logger(__name__)


@dataclass
class ConformalCalibrator:
    """Split-conformal and isotonic probability calibrator fitted strictly on cal_idx."""

    model_key: str
    cal_probs_legit: np.ndarray
    cal_labels: np.ndarray
    cal_nonconformity_scores: np.ndarray
    cal_scores_phishing: np.ndarray
    cal_scores_legitimate: np.ndarray
    iso_calibrator: IsotonicRegression

    @staticmethod
    def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        """Compute exact split-conformal finite-sample quantile ceil((n+1)*(1-alpha))/n."""
        n = len(scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(scores, q_level, method="higher"))

    def get_threshold(self, alpha: float, mondrian: bool = False) -> tuple[float, float]:
        """Return nonconformity thresholds (q_phish, q_legit) for significance level alpha."""
        if not 0.005 <= alpha <= 0.50:
            raise ValueError("Significance level alpha must be in [0.005, 0.50].")
        if mondrian:
            return (
                self.finite_sample_quantile(self.cal_scores_phishing, alpha),
                self.finite_sample_quantile(self.cal_scores_legitimate, alpha),
            )
        q = self.finite_sample_quantile(self.cal_nonconformity_scores, alpha)
        return q, q

    def predict_calibrated_phishing_prob(self, raw_probs_legit: np.ndarray) -> np.ndarray:
        """Return isotonic-calibrated P(Phishing | x) in [0, 1]."""
        raw_phish = np.clip(1.0 - np.asarray(raw_probs_legit, dtype=np.float64), 0.0, 1.0)
        return np.clip(self.iso_calibrator.predict(raw_phish), 0.0, 1.0)

    def predict_risk_score(self, raw_probs_legit: np.ndarray) -> np.ndarray:
        """Return calibrated model-derived 0-100 phishing risk score."""
        return np.round(self.predict_calibrated_phishing_prob(raw_probs_legit) * 100.0, 2)

    def predict_sets(
        self,
        raw_probs_legit: np.ndarray,
        alpha: float = 0.05,
        mondrian: bool = False,
    ) -> list[tuple[int, ...]]:
        """Generate prediction sets C_alpha(x) subset of {0=Phishing, 1=Legitimate}."""
        p_legit = np.asarray(raw_probs_legit, dtype=np.float64)
        p_phish = 1.0 - p_legit
        q_phish, q_legit = self.get_threshold(alpha, mondrian=mondrian)

        sets: list[tuple[int, ...]] = []
        for pp, pl in zip(p_phish, p_legit):
            members = []
            if (1.0 - pp) <= q_phish:
                members.append(0)
            if (1.0 - pl) <= q_legit:
                members.append(1)
            sets.append(tuple(members))
        return sets


def evaluate_conformal_grid(
    calibrator: ConformalCalibrator,
    test_probs_legit: np.ndarray,
    y_test: np.ndarray,
    alphas: list[float] | None = None,
    mondrian: bool = False,
) -> pd.DataFrame:
    """Evaluate empirical coverage, set size, singleton/ambiguous/empty rates across alpha."""
    if alphas is None:
        alphas = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]

    rows = []
    for alpha in alphas:
        q_p, q_l = calibrator.get_threshold(alpha, mondrian=mondrian)
        pred_sets = calibrator.predict_sets(test_probs_legit, alpha=alpha, mondrian=mondrian)
        covered = np.array([int(y in s) for y, s in zip(y_test, pred_sets)], dtype=np.float64)
        sizes = np.array([len(s) for s in pred_sets], dtype=np.float64)

        phish_mask = y_test == 0
        legit_mask = y_test == 1
        rows.append(
            {
                "alpha": alpha,
                "target_coverage": round(1.0 - alpha, 4),
                "empirical_coverage": round(float(np.mean(covered)), 4),
                "phishing_class_coverage": round(float(np.mean(covered[phish_mask])), 4),
                "legitimate_class_coverage": round(float(np.mean(covered[legit_mask])), 4),
                "avg_set_size": round(float(np.mean(sizes)), 4),
                "singleton_rate": round(float(np.mean(sizes == 1)), 4),
                "ambiguous_rate": round(float(np.mean(sizes == 2)), 4),
                "empty_rate": round(float(np.mean(sizes == 0)), 4),
                "q_phishing": round(q_p, 6),
                "q_legitimate": round(q_l, 6),
                "mondrian": mondrian,
            }
        )
    return pd.DataFrame(rows)


def _compute_ece(y_true_binary: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_binary)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true_binary[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def run_conformal_and_calibration(model_key: str | None = None) -> dict[str, Any]:
    """Fit split-conformal & isotonic calibrator on cal_idx and evaluate on untouched test_idx."""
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
    cal_idx = splits["cal_idx"]
    test_idx = splits["test_idx"]

    X_cal = X_url.iloc[cal_idx].to_numpy(dtype=np.float64)
    y_cal = y_all[cal_idx]
    X_test = X_url.iloc[test_idx].to_numpy(dtype=np.float64)
    y_test = y_all[test_idx]

    cal_probs_legit = pipe.predict_proba(X_cal)[:, 1]
    test_probs_legit = pipe.predict_proba(X_test)[:, 1]

    # Nonconformity score s_i = 1 - p(y_i | x_i)
    cal_p_true = np.where(y_cal == 1, cal_probs_legit, 1.0 - cal_probs_legit)
    cal_scores = 1.0 - cal_p_true
    cal_scores_phish = cal_scores[y_cal == 0]
    cal_scores_legit = cal_scores[y_cal == 1]

    # Isotonic calibration on cal_idx ONLY for 0-100 risk score
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(1.0 - cal_probs_legit, (1 - y_cal).astype(np.float64))

    # Instantiate via phishguard.conformal module (never __main__) so joblib pickles cleanly
    from phishguard.conformal import ConformalCalibrator as _CalCls

    calibrator = _CalCls(
        model_key=model_key,
        cal_probs_legit=cal_probs_legit,
        cal_labels=y_cal,
        cal_nonconformity_scores=cal_scores,
        cal_scores_phishing=cal_scores_phish,
        cal_scores_legitimate=cal_scores_legit,
        iso_calibrator=iso,
    )
    joblib.dump(calibrator, ADVANCED_MODELS_DIR / "conformal_calibrator.joblib")

    # Also build & persist model-specific conformal calibrators for all 6 URL-only models
    # so switching models in the Streamlit URL Scanner uses genuine per-model calibration.
    all_model_keys = [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "svm",
        "gradient_boosting",
        "xgboost",
    ]
    all_calibrators: dict[str, ConformalCalibrator] = {model_key: calibrator}
    per_model_conformal_rows: list[dict[str, Any]] = []
    test_probs_by_model: dict[str, np.ndarray] = {}
    for mk in all_model_keys:
        if mk == model_key:
            c_obj = calibrator
            mk_test_probs = test_probs_legit
        else:
            try:
                mk_pipe, _ = load_saved_url_pipeline(mk)
            except FileNotFoundError:
                continue
            mk_cal_probs = mk_pipe.predict_proba(X_cal)[:, 1]
            mk_test_probs = mk_pipe.predict_proba(X_test)[:, 1]
            mk_p_true = np.where(y_cal == 1, mk_cal_probs, 1.0 - mk_cal_probs)
            mk_scores = 1.0 - mk_p_true
            mk_iso = IsotonicRegression(out_of_bounds="clip")
            mk_iso.fit(1.0 - mk_cal_probs, (1 - y_cal).astype(np.float64))
            c_obj = _CalCls(
                model_key=mk,
                cal_probs_legit=mk_cal_probs,
                cal_labels=y_cal,
                cal_nonconformity_scores=mk_scores,
                cal_scores_phishing=mk_scores[y_cal == 0],
                cal_scores_legitimate=mk_scores[y_cal == 1],
                iso_calibrator=mk_iso,
            )
            all_calibrators[mk] = c_obj

        test_probs_by_model[mk] = mk_test_probs
        grid_mk = evaluate_conformal_grid(c_obj, mk_test_probs, y_test, alphas=[0.05], mondrian=False)
        row_05 = grid_mk.iloc[0].to_dict()
        row_05["model_key"] = mk
        per_model_conformal_rows.append(row_05)

    joblib.dump(all_calibrators, ADVANCED_MODELS_DIR / "conformal_calibrators_all.joblib")
    np.savez(METRICS_DIR / "test_probs_url_only.npz", y_test=y_test, **test_probs_by_model)
    pd.DataFrame(per_model_conformal_rows).to_csv(
        METRICS_DIR / "conformal_all_models_alpha005.csv", index=False
    )

    # Evaluate Standard & Mondrian Conformal Prediction
    df_std = evaluate_conformal_grid(calibrator, test_probs_legit, y_test, mondrian=False)
    df_mon = evaluate_conformal_grid(calibrator, test_probs_legit, y_test, mondrian=True)
    df_combined = pd.concat([df_std, df_mon], ignore_index=True)
    df_combined.to_csv(METRICS_DIR / "conformal_evaluation.csv", index=False)

    # Evaluate probability calibration (uncalibrated vs isotonic calibrated)
    y_test_phish = (1 - y_test).astype(np.float64)
    raw_phish_test = 1.0 - test_probs_legit
    cal_phish_test = calibrator.predict_calibrated_phishing_prob(test_probs_legit)

    brier_raw = float(brier_score_loss(y_test_phish, raw_phish_test))
    brier_cal = float(brier_score_loss(y_test_phish, cal_phish_test))
    ece_raw = _compute_ece(y_test_phish, raw_phish_test)
    ece_cal = _compute_ece(y_test_phish, cal_phish_test)

    # Plot 1: Empirical Coverage vs Target (1 - alpha)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(df_std["alpha"], df_std["target_coverage"], "k--", label="Target Coverage (1 - alpha)")
    ax.plot(df_std["alpha"], df_std["empirical_coverage"], "o-", color="#2B4C7E", lw=2, label="Standard Split Conformal (All)")
    ax.plot(df_mon["alpha"], df_mon["phishing_class_coverage"], "s--", color="#D64550", label="Mondrian Coverage (Phishing Class)")
    ax.plot(df_mon["alpha"], df_mon["legitimate_class_coverage"], "^--", color="#1F7A8C", label="Mondrian Coverage (Legitimate Class)")
    ax.set_xlabel("Significance Level (alpha)")
    ax.set_ylabel("Empirical Held-Out Test Coverage")
    ax.set_title("Split-Conformal Empirical Coverage vs Target Coverage")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "conformal_coverage_curve.png")
    plt.close(fig)

    # Plot 2: Singleton / Ambiguous / Empty Rates across alpha
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(df_std["alpha"], df_std["singleton_rate"] * 100, "o-", color="#1F7A8C", lw=2, label="Singleton Set ({Phish} or {Legit})")
    ax.plot(df_std["alpha"], df_std["ambiguous_rate"] * 100, "s-", color="#E09F3E", lw=2, label="Ambiguous Set {Phish, Legit}")
    ax.plot(df_std["alpha"], df_std["empty_rate"] * 100, "^-", color="#D64550", lw=2, label="Empty Set {}")
    ax.set_xlabel("Significance Level (alpha)")
    ax.set_ylabel("Percentage of Held-Out Test URLs (%)")
    ax.set_title("Conformal Prediction Set Composition Across Significance Levels")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "conformal_set_sizes.png")
    plt.close(fig)

    # Plot 3: Reliability Diagram (Probability Calibration)
    prob_true_raw, prob_pred_raw = calibration_curve(y_test_phish, raw_phish_test, n_bins=12, strategy="quantile")
    prob_true_cal, prob_pred_cal = calibration_curve(y_test_phish, cal_phish_test, n_bins=12, strategy="quantile")
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(prob_pred_raw, prob_true_raw, "o-", color="#D64550", label=f"Raw Model (Brier={brier_raw:.4f}, ECE={ece_raw:.4f})")
    ax.plot(prob_pred_cal, prob_true_cal, "s-", color="#1F7A8C", label=f"Isotonic Calibrated (Brier={brier_cal:.4f}, ECE={ece_cal:.4f})")
    ax.set_xlabel("Mean Predicted Phishing Probability")
    ax.set_ylabel("Observed Empirical Phishing Fraction")
    ax.set_title(f"Calibration Reliability Curve ({meta.get('display_name', model_key)})")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "probability_calibration_curve.png")
    plt.close(fig)

    cal_summary = {
        "model_key": model_key,
        "display_name": meta.get("display_name", model_key),
        "n_calibration": int(len(y_cal)),
        "n_test": int(len(y_test)),
        "brier_raw": round(brier_raw, 6),
        "brier_calibrated": round(brier_cal, 6),
        "ece_raw": round(ece_raw, 6),
        "ece_calibrated": round(ece_cal, 6),
        "default_alpha_0_05": df_std[df_std["alpha"] == 0.05].iloc[0].to_dict(),
    }
    with open(METRICS_DIR / "calibration_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(cal_summary, f, indent=2)

    logger.info(
        "Conformal & Calibration complete: alpha=0.05 coverage=%.4f, Brier raw=%.4f -> cal=%.4f",
        cal_summary["default_alpha_0_05"]["empirical_coverage"],
        brier_raw,
        brier_cal,
    )
    return cal_summary


if __name__ == "__main__":
    run_conformal_and_calibration()
