"""Dataset retrieval, validation, and loading for the UCI PhiUSIIL Phishing URL Dataset (ID 967)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from phishguard.config import (
    RAW_DATA_DIR,
    RAW_DATASET_PATH,
    TARGET_COL,
    UCI_DATASET_ID,
    UCI_DATASET_URL,
    UCI_DIRECT_ZIP_URL,
    ensure_directories,
)
from phishguard.logger import get_logger

logger = get_logger(__name__)

EXPECTED_RAW_RECORDS: int = 235_795

DATASET_ATTRIBUTION: dict[str, Any] = {
    "title": "PhiUSIIL Phishing URL (Website)",
    "uci_id": UCI_DATASET_ID,
    "url": UCI_DATASET_URL,
    "authors": "Arvind Prasad, Shalini Chandra",
    "year": 2024,
    "doi": "10.24432/C55D02",
    "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
    "expected_rows": EXPECTED_RAW_RECORDS,
    "target_column": TARGET_COL,
    "target_mapping": {1: "Legitimate", 0: "Phishing"},
    "notes": (
        "Preserved unaltered in data/raw/. Label 1 denotes legitimate URLs/websites; "
        "label 0 denotes phishing URLs/websites."
    ),
}


def download_uci_dataset(
    dest_path: Path = RAW_DATASET_PATH,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download the official UCI PhiUSIIL Phishing URL Dataset (ID 967) if not present.

    Tries the direct UCI static archive zip first (fast, preserves exact CSV),
    then falls back to `ucimlrepo.fetch_ucirepo(id=967)`.
    """
    ensure_directories()
    if dest_path.exists() and not force:
        logger.info("Dataset already exists at %s", dest_path)
        return dest_path

    # Primary: Official UCI static ZIP archive
    try:
        logger.info("Downloading UCI PhiUSIIL dataset from %s ...", UCI_DIRECT_ZIP_URL)
        resp = requests.get(UCI_DIRECT_ZIP_URL, timeout=timeout)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if not csv_members:
                raise FileNotFoundError("No CSV file found inside UCI dataset zip archive.")
            member = csv_members[0]
            logger.info("Extracting %s -> %s", member, dest_path)
            with zf.open(member) as src, open(dest_path, "wb") as dst:
                dst.write(src.read())
        return dest_path
    except Exception as exc:
        logger.warning("Direct UCI ZIP download failed (%s). Trying ucimlrepo...", exc)

    # Fallback: ucimlrepo
    try:
        from ucimlrepo import fetch_ucirepo

        logger.info("Fetching UCI dataset ID %d via ucimlrepo...", UCI_DATASET_ID)
        dataset = fetch_ucirepo(id=UCI_DATASET_ID)
        if dataset.data.original is not None:
            df = dataset.data.original
        else:
            df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        df.to_csv(dest_path, index=False)
        logger.info("Saved dataset via ucimlrepo to %s (%d rows)", dest_path, len(df))
        return dest_path
    except Exception as exc:
        raise RuntimeError(
            f"Unable to download UCI PhiUSIIL dataset (ID {UCI_DATASET_ID}). "
            f"Please download manually from {UCI_DATASET_URL} and place the CSV at {dest_path}."
        ) from exc


def load_raw_dataset(path: Path = RAW_DATASET_PATH, auto_download: bool = True) -> pd.DataFrame:
    """Load the preserved raw UCI PhiUSIIL dataset without modifying original records."""
    if not path.exists():
        if auto_download:
            download_uci_dataset(dest_path=path)
        else:
            raise FileNotFoundError(
                f"Dataset not found at {path}. Run `python -m phishguard.data_loader` "
                f"or download from {UCI_DATASET_URL}."
            )

    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded raw dataset: shape=%s from %s", df.shape, path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}' not found in dataset.")
    return df


def inspect_raw_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Perform a comprehensive schema, quality, cardinality, and integrity inspection."""
    n_rows, n_cols = df.shape
    missing_per_col = df.isna().sum()
    missing_cols = {
        col: int(cnt) for col, cnt in missing_per_col.items() if int(cnt) > 0
    }
    duplicate_rows = int(df.duplicated().sum())
    duplicate_urls = int(df["URL"].duplicated().sum()) if "URL" in df.columns else None

    class_counts = {int(k): int(v) for k, v in df[TARGET_COL].value_counts().items()}
    class_pct = {
        int(k): round(float(v) / n_rows * 100.0, 4)
        for k, v in df[TARGET_COL].value_counts().items()
    }

    column_summary = []
    for col in df.columns:
        series = df[col]
        nunique = int(series.nunique(dropna=True))
        is_numeric = bool(pd.api.types.is_numeric_dtype(series))
        entry: dict[str, Any] = {
            "column": col,
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "nunique": nunique,
            "cardinality_ratio": round(nunique / n_rows, 6),
        }
        if is_numeric and col != TARGET_COL:
            entry["min"] = float(series.min())
            entry["max"] = float(series.max())
            entry["mean"] = round(float(series.mean()), 4)
            entry["std"] = round(float(series.std()), 4)
        column_summary.append(entry)

    invalid_labels = [
        int(v) for v in df[TARGET_COL].dropna().unique() if int(v) not in (0, 1)
    ]

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "matches_expected_235795": n_rows == EXPECTED_RAW_RECORDS,
        "missing_total": int(missing_per_col.sum()),
        "missing_by_column": missing_cols,
        "duplicate_full_rows": duplicate_rows,
        "duplicate_urls": duplicate_urls,
        "invalid_labels": invalid_labels,
        "class_counts": class_counts,
        "class_percentages": class_pct,
        "columns": column_summary,
    }


if __name__ == "__main__":
    ensure_directories()
    csv_path = download_uci_dataset()
    dataframe = load_raw_dataset(csv_path, auto_download=False)
    report = inspect_raw_dataset(dataframe)
    print(f"Rows: {report['n_rows']}, Cols: {report['n_cols']}")
    print(f"Class counts: {report['class_counts']} ({report['class_percentages']})")
    print(f"Missing total: {report['missing_total']}, Duplicates: {report['duplicate_full_rows']}")
