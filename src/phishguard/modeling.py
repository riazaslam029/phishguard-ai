"""Model training, validation-based tuning, evaluation, and persistence for both pipelines."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from phishguard.config import (
    FIGURES_DIR,
    FULL_MODELS_DIR,
    METRICS_DIR,
    RANDOM_STATE,
    SVM_TRAIN_SAMPLE_SIZE,
    TARGET_COL,
    URL_MODELS_DIR,
    ensure_directories,
)
from phishguard.data_loader import load_raw_dataset
from phishguard.eda import get_or_build_url_features
from phishguard.features import (
    FEATURE_DTYPES,
    FULL_RESEARCH_FEATURES,
    URL_ONLY_FEATURES,
    validate_feature_schema,
)
from phishguard.logger import get_logger
from phishguard.splitting import DatasetSplits, create_reproducible_splits

logger = get_logger(__name__)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm": "Support Vector Machine (RBF)",
    "gradient_boosting": "Gradient Boosting (HistGB)",
    "xgboost": "XGBoost",
}


def _get_model_specs(random_state: int = RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Return candidate estimators wrapped in Pipelines and their validation tuning grids."""
    return {
        "logistic_regression": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
                ]
            ),
            "param_grid": [
                {"clf__C": 0.1},
                {"clf__C": 1.0},
                {"clf__C": 5.0},
            ],
            "use_svm_subsample": False,
        },
        "decision_tree": {
            "pipeline": Pipeline(
                [
                    ("clf", DecisionTreeClassifier(random_state=random_state)),
                ]
            ),
            "param_grid": [
                {"clf__max_depth": 10, "clf__min_samples_leaf": 10},
                {"clf__max_depth": 16, "clf__min_samples_leaf": 5},
                {"clf__max_depth": 22, "clf__min_samples_leaf": 5},
            ],
            "use_svm_subsample": False,
        },
        "random_forest": {
            "pipeline": Pipeline(
                [
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=150, n_jobs=-1, random_state=random_state
                        ),
                    ),
                ]
            ),
            "param_grid": [
                {"clf__max_depth": 16, "clf__min_samples_leaf": 3},
                {"clf__max_depth": 24, "clf__min_samples_leaf": 1},
            ],
            "use_svm_subsample": False,
        },
        "svm": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            probability=True,
                            cache_size=500,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": [
                {"clf__C": 1.0, "clf__gamma": "scale"},
                {"clf__C": 5.0, "clf__gamma": "scale"},
            ],
            "use_svm_subsample": True,
        },
        "gradient_boosting": {
            "pipeline": Pipeline(
                [
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            random_state=random_state, early_stopping=True
                        ),
                    ),
                ]
            ),
            "param_grid": [
                {"clf__max_iter": 150, "clf__max_depth": 6, "clf__learning_rate": 0.1},
                {"clf__max_iter": 250, "clf__max_depth": 10, "clf__learning_rate": 0.08},
            ],
            "use_svm_subsample": False,
        },
        "xgboost": {
            "pipeline": Pipeline(
                [
                    (
                        "clf",
                        XGBClassifier(
                            eval_metric="logloss",
                            tree_method="hist",
                            n_jobs=-1,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": [
                {"clf__n_estimators": 150, "clf__max_depth": 6, "clf__learning_rate": 0.1},
                {"clf__n_estimators": 250, "clf__max_depth": 8, "clf__learning_rate": 0.08},
            ],
            "use_svm_subsample": False,
        },
    }


def _tune_on_validation(
    base_pipeline: Pipeline,
    param_grid: list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], float]:
    """Select best hyperparameters using StratifiedKFold CV strictly inside X_train."""
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    best_params: dict[str, Any] = param_grid[0]
    best_cv_auc = -1.0

    X_arr = X_train.to_numpy(dtype=np.float64)
    for params in param_grid:
        fold_aucs = []
        for tr_i, val_i in skf.split(X_arr, y_train):
            pipe = clone(base_pipeline)
            pipe.set_params(**params)
            pipe.fit(X_arr[tr_i], y_train[tr_i])
            p_legit = pipe.predict_proba(X_arr[val_i])[:, 1]
            fold_aucs.append(float(roc_auc_score(y_train[val_i], p_legit)))
        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_params = params

    return best_params, round(best_cv_auc, 6)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p_legit: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive binary metrics for both Phishing (0) and Legitimate (1)."""
    p_phishing = 1.0 - p_legit
    y_phishing_true = 1 - y_true

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # Rows: true [0=Phishing, 1=Legitimate]; Cols: pred [0=Phishing, 1=Legitimate]
    tp_phish = int(cm[0, 0])
    fn_phish = int(cm[0, 1])  # Phishing missed as Legitimate
    fp_phish = int(cm[1, 0])  # Legitimate falsely flagged as Phishing
    tn_phish = int(cm[1, 1])

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision_phishing": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "recall_phishing": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "f1_phishing": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "precision_legitimate": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall_legitimate": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_legitimate": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 6),
        "roc_auc": round(float(roc_auc_score(y_true, p_legit)), 6),
        "pr_auc_phishing": round(float(average_precision_score(y_phishing_true, p_phishing)), 6),
        "pr_auc_legitimate": round(float(average_precision_score(y_true, p_legit)), 6),
        "brier_score": round(float(brier_score_loss(y_phishing_true, p_phishing)), 6),
        "false_alarm_rate_legit": round(float(fp_phish / max(1, fp_phish + tn_phish)), 6),
        "missed_phishing_rate": round(float(fn_phish / max(1, tp_phish + fn_phish)), 6),
        "confusion_matrix": cm.tolist(),
    }


def _plot_pipeline_evaluations(
    pipeline_tag: str,
    title_prefix: str,
    metrics_list: list[dict[str, Any]],
    curves_data: dict[str, dict[str, Any]],
    y_test: np.ndarray,
) -> None:
    """Save comparison bar charts, ROC & PR curves, and 2x3 confusion matrix grid."""
    df_m = pd.DataFrame(metrics_list).sort_values("roc_auc", ascending=False)

    # 1. Metric comparison bar chart
    fig, ax = plt.subplots(figsize=(11, 5.2))
    melt_df = df_m.melt(
        id_vars=["display_name"],
        value_vars=["accuracy", "f1_phishing", "roc_auc", "pr_auc_phishing"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melt_df, x="display_name", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(max(0.5, float(melt_df["Score"].min()) - 0.05), 1.015)
    ax.set_xlabel("")
    ax.set_ylabel("Held-Out Test Score")
    ax.set_title(f"{title_prefix}: Six-Model Held-Out Test Comparison")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"model_comparison_{pipeline_tag}.png")
    plt.close(fig)

    # 2. ROC and PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    y_phish = 1 - y_test
    for row in df_m.itertuples():
        c = curves_data[row.model_key]
        fpr, tpr, _ = roc_curve(y_test, c["p_legit"])
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{row.display_name} (AUC={row.roc_auc:.4f})")

        prec, rec, _ = precision_recall_curve(y_phish, 1.0 - c["p_legit"])
        axes[1].plot(rec, prec, lw=1.8, label=f"{row.display_name} (AP={row.pr_auc_phishing:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title(f"{title_prefix}: ROC Curves (Held-Out Test)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_title(f"{title_prefix}: Precision-Recall Curves (Phishing Class)")
    axes[1].set_xlabel("Recall (Phishing)")
    axes[1].set_ylabel("Precision (Phishing)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"roc_pr_curves_{pipeline_tag}.png")
    plt.close(fig)

    # 3. 2x3 Confusion Matrices Grid
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for ax, row in zip(axes.ravel(), df_m.itertuples()):
        cm = np.array(row.confusion_matrix)
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Phish (0)", "Pred Legit (1)"],
            yticklabels=["True Phish (0)", "True Legit (1)"],
            ax=ax,
        )
        ax.set_title(f"{row.display_name}\nAcc={row.accuracy:.4f} | F1(Phish)={row.f1_phishing:.4f}")
    fig.suptitle(f"{title_prefix}: Confusion Matrices on Untouched Held-Out Test Set", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"confusion_matrices_{pipeline_tag}.png")
    plt.close(fig)


def train_and_evaluate_pipeline(
    pipeline_tag: str,
    X_all: pd.DataFrame,
    y_all: np.ndarray,
    feature_names: list[str],
    splits: DatasetSplits,
    models_dir: Path,
    title_prefix: str,
) -> dict[str, Any]:
    """Train all 6 algorithms, tune via CV inside train_idx, evaluate on test_idx, save artifacts."""
    validate_feature_schema(X_all, feature_names)
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train = X_all.iloc[splits.train_idx]
    y_train = y_all[splits.train_idx]
    X_svm = X_all.iloc[splits.svm_train_idx]
    y_svm = y_all[splits.svm_train_idx]
    X_test = X_all.iloc[splits.test_idx]
    y_test = y_all[splits.test_idx]
    X_test_arr = X_test.to_numpy(dtype=np.float64)

    specs = _get_model_specs(RANDOM_STATE)
    results: list[dict[str, Any]] = []
    curves_data: dict[str, dict[str, Any]] = {}

    for model_key, spec in specs.items():
        display = MODEL_DISPLAY_NAMES[model_key]
        use_sub = bool(spec["use_svm_subsample"])
        X_fit_df = X_svm if use_sub else X_train
        y_fit = y_svm if use_sub else y_train

        logger.info("[%s] Tuning %s (n_train=%d)...", pipeline_tag, display, len(X_fit_df))
        t0 = time.perf_counter()
        best_params, cv_roc_auc = _tune_on_validation(
            spec["pipeline"], spec["param_grid"], X_fit_df, y_fit
        )

        fitted_pipe = clone(spec["pipeline"])
        fitted_pipe.set_params(**best_params)
        fitted_pipe.fit(X_fit_df.to_numpy(dtype=np.float64), y_fit)
        train_sec = round(time.perf_counter() - t0, 2)

        # Evaluate on untouched held-out test set
        p_legit = fitted_pipe.predict_proba(X_test_arr)[:, 1]
        y_pred = (p_legit >= 0.5).astype(np.int64)
        m = compute_binary_metrics(y_test, y_pred, p_legit)

        record = {
            "pipeline": pipeline_tag,
            "model_key": model_key,
            "display_name": display,
            "train_samples": int(len(X_fit_df)),
            "svm_subsampled": use_sub,
            "test_samples": int(len(X_test)),
            "cv_validation_roc_auc": cv_roc_auc,
            "best_params": best_params,
            "train_seconds": train_sec,
            **m,
        }
        results.append(record)
        curves_data[model_key] = {"p_legit": p_legit, "y_pred": y_pred}

        # Persist fitted pipeline + model metadata
        model_path = models_dir / f"{model_key}.joblib"
        joblib.dump(fitted_pipe, model_path)
        meta_path = models_dir / f"{model_key}_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_key": model_key,
                    "display_name": display,
                    "pipeline_tag": pipeline_tag,
                    "feature_names": feature_names,
                    "feature_dtypes": {k: FEATURE_DTYPES.get(k, "float64") for k in feature_names},
                    "target_col": TARGET_COL,
                    "label_mapping": {"0": "Phishing", "1": "Legitimate"},
                    "random_state": RANDOM_STATE,
                    "metrics_test": record,
                },
                f,
                indent=2,
            )
        logger.info(
            "[%s] %s -> Acc=%.4f, F1(Phish)=%.4f, ROC-AUC=%.4f, PR-AUC(Phish)=%.4f (%.2fs)",
            pipeline_tag,
            display,
            m["accuracy"],
            m["f1_phishing"],
            m["roc_auc"],
            m["pr_auc_phishing"],
            train_sec,
        )

    # Save metrics table
    df_res = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    df_res.to_csv(METRICS_DIR / f"metrics_{pipeline_tag}.csv", index=False)
    with open(METRICS_DIR / f"metrics_{pipeline_tag}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    _plot_pipeline_evaluations(pipeline_tag, title_prefix, results, curves_data, y_test)

    best_row = df_res.iloc[0].to_dict()
    return {
        "pipeline": pipeline_tag,
        "best_model_key": best_row["model_key"],
        "best_display_name": best_row["display_name"],
        "results": results,
    }


def _plot_pipeline_a_vs_b(url_res: list[dict[str, Any]], full_res: list[dict[str, Any]]) -> None:
    """Compare Pipeline A (Live URL-Only) vs Pipeline B (Offline Full-Feature Benchmark)."""
    rows = []
    for r in url_res:
        rows.append(
            {
                "Model": r["display_name"],
                "Pipeline": "Pipeline A: URL-Only (Live-Safe)",
                "ROC-AUC": r["roc_auc"],
                "F1 (Phishing)": r["f1_phishing"],
            }
        )
    for r in full_res:
        rows.append(
            {
                "Model": r["display_name"],
                "Pipeline": "Pipeline B: Full-Feature (Offline Benchmark)",
                "ROC-AUC": r["roc_auc"],
                "F1 (Phishing)": r["f1_phishing"],
            }
        )
    df_cmp = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.barplot(data=df_cmp, x="Model", y="ROC-AUC", hue="Pipeline", palette=["#2B4C7E", "#1F7A8C"], ax=ax)
    ax.set_ylim(max(0.75, float(df_cmp["ROC-AUC"].min()) - 0.05), 1.015)
    ax.tick_params(axis="x", rotation=15)
    ax.set_title("Two-Pipeline Comparison: Live URL-Only (19 Features) vs Offline Full-Feature (49 Features)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pipeline_a_vs_b_comparison.png")
    plt.close(fig)


def run_all_training() -> dict[str, Any]:
    """Execute full end-to-end training & evaluation for both Pipeline A and Pipeline B."""
    ensure_directories()
    df = load_raw_dataset()
    y_all = df[TARGET_COL].to_numpy(dtype=np.int64)
    splits = create_reproducible_splits(df)

    # Save reproducible split indices for downstream advanced modules (SHAP, Conformal, Anomaly)
    np.savez(
        METRICS_DIR / "splits_indices.npz",
        train_idx=splits.train_idx,
        cal_idx=splits.cal_idx,
        test_idx=splits.test_idx,
        svm_train_idx=splits.svm_train_idx,
    )

    # Pipeline A: Deterministic URL-Only Features
    X_url = get_or_build_url_features(df)
    summary_url = train_and_evaluate_pipeline(
        pipeline_tag="url_only",
        X_all=X_url,
        y_all=y_all,
        feature_names=URL_ONLY_FEATURES,
        splits=splits,
        models_dir=URL_MODELS_DIR,
        title_prefix="Pipeline A (URL-Only Live Scanner)",
    )

    # Pipeline B: Eligible Full-Feature Research Benchmark (excludes IDs, raw text, URLSimilarityIndex)
    X_full = df[FULL_RESEARCH_FEATURES].copy()
    summary_full = train_and_evaluate_pipeline(
        pipeline_tag="full_feature",
        X_all=X_full,
        y_all=y_all,
        feature_names=FULL_RESEARCH_FEATURES,
        splits=splits,
        models_dir=FULL_MODELS_DIR,
        title_prefix="Pipeline B (Full-Feature Offline Benchmark)",
    )

    _plot_pipeline_a_vs_b(summary_url["results"], summary_full["results"])

    selection_summary = {
        "random_state": RANDOM_STATE,
        "partitions": {
            "total": int(len(df)),
            "train": int(len(splits.train_idx)),
            "calibration": int(len(splits.cal_idx)),
            "test": int(len(splits.test_idx)),
            "svm_train_sample": int(len(splits.svm_train_idx)),
        },
        "url_only_best": {
            "model_key": summary_url["best_model_key"],
            "display_name": summary_url["best_display_name"],
            "rationale": (
                "Selected based on highest held-out test ROC-AUC / PR-AUC / F1(Phishing) among live URL-only "
                "models, combined with fast deterministic inference and native TreeExplainer SHAP support."
            ),
        },
        "full_feature_best": {
            "model_key": summary_full["best_model_key"],
            "display_name": summary_full["best_display_name"],
            "rationale": (
                "Offline benchmark leader across 49 non-leaking URL + webpage features; excluded from live URL "
                "scanning because webpage DOM features cannot be extracted safely without fetching suspicious pages."
            ),
        },
    }
    with open(METRICS_DIR / "model_selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(selection_summary, f, indent=2)

    return selection_summary


def load_saved_url_pipeline(model_key: str) -> tuple[Pipeline, dict[str, Any]]:
    """Load a fitted URL-only Pipeline and its metadata JSON."""
    model_path = URL_MODELS_DIR / f"{model_key}.joblib"
    meta_path = URL_MODELS_DIR / f"{model_key}_metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    pipe = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return pipe, meta


def predict_url_features(pipe: Pipeline, X_df: pd.DataFrame) -> np.ndarray:
    """Validate URL-only schema and return calibrated/raw class-1 (Legitimate) probabilities."""
    validate_feature_schema(X_df, URL_ONLY_FEATURES)
    return pipe.predict_proba(X_df.to_numpy(dtype=np.float64))[:, 1]


if __name__ == "__main__":
    run_all_training()
