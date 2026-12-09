"""Centralized configuration, paths, constants, and academic metadata for PhishGuard AI."""

from __future__ import annotations

import os
from pathlib import Path

# Project root: phishguard-ai/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"

MODELS_DIR: Path = PROJECT_ROOT / "models"
URL_MODELS_DIR: Path = MODELS_DIR / "url_only"
FULL_MODELS_DIR: Path = MODELS_DIR / "full_feature"
HYBRID_MODELS_DIR: Path = MODELS_DIR / "hybrid"
ADVANCED_MODELS_DIR: Path = MODELS_DIR / "advanced"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

RAW_DATASET_FILENAME: str = "PhiUSIIL_Phishing_URL_Dataset.csv"
RAW_DATASET_PATH: Path = RAW_DATA_DIR / RAW_DATASET_FILENAME

UCI_DATASET_ID: int = 967
UCI_DATASET_URL: str = (
    "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset"
)
UCI_DIRECT_ZIP_URL: str = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
)

# Reproducibility and split ratios
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20          # 20% untouched held-out final test set
CALIBRATION_SIZE: float = 0.15   # 15% of remaining (or 12% overall) for conformal + probability calibration
SVM_TRAIN_SAMPLE_SIZE: int = 25000  # Documented reproducible sample for RBF-SVM training

# Label encoding in official UCI PhiUSIIL dataset:
# 1 = Legitimate, 0 = Phishing
TARGET_COL: str = "label"
LABEL_LEGITIMATE: int = 1
LABEL_PHISHING: int = 0
LABEL_NAMES: dict[int, str] = {
    LABEL_PHISHING: "Phishing",
    LABEL_LEGITIMATE: "Legitimate",
}

ACADEMIC_META: dict[str, str] = {
    "project_name": "PhishGuard AI — Intelligent Phishing URL and Website Detection System",
    "course": "AIC354 — Machine Learning Fundamentals",
    "instructor": "Fraz Aslam",
    "max_marks": "50",
    "dataset": "UCI PhiUSIIL Phishing URL (Website) Dataset (ID 967)",
    "dataset_license": "CC BY 4.0",
}


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for path in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EXTERNAL_DATA_DIR,
        URL_MODELS_DIR,
        FULL_MODELS_DIR,
        HYBRID_MODELS_DIR,
        ADVANCED_MODELS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        DOCS_DIR,
        NOTEBOOKS_DIR,
    ):
        os.makedirs(path, exist_ok=True)
