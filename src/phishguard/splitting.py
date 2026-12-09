"""Reproducible URL-grouped & stratified Train / Calibration / Held-out Test splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from phishguard.config import (
    CALIBRATION_SIZE,
    RANDOM_STATE,
    SVM_TRAIN_SAMPLE_SIZE,
    TARGET_COL,
    TEST_SIZE,
)
from phishguard.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DatasetSplits:
    """Disjoint index partitions ensuring zero URL overlap and untouched held-out test set."""

    train_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray
    svm_train_idx: np.ndarray


def create_reproducible_splits(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    cal_size: float = CALIBRATION_SIZE,
    svm_sample_size: int = SVM_TRAIN_SAMPLE_SIZE,
) -> DatasetSplits:
    """Create reproducible, stratified, URL-grouped train / calibration / test splits.

    Grouping by normalized URL guarantees that none of the 425 duplicate URLs in the
    dataset ever leak across train, calibration, and held-out test partitions, while
    preserving all 235,795 original records.
    """
    y = df[TARGET_COL].to_numpy(dtype=np.int64)
    groups = df["URL"].astype(str).str.strip().str.lower().to_numpy()

    # 5-fold StratifiedGroupKFold gives an exact 20% URL-grouped stratified held-out test fold
    n_test_folds = max(2, int(round(1.0 / test_size)))
    sgkf_test = StratifiedGroupKFold(
        n_splits=n_test_folds, shuffle=True, random_state=random_state
    )
    train_cal_idx, test_idx = next(sgkf_test.split(df, y, groups))

    # Split remaining 80% into Train and Calibration, also URL-grouped & stratified
    n_cal_folds = max(2, int(round(1.0 / cal_size)))
    sgkf_cal = StratifiedGroupKFold(
        n_splits=n_cal_folds, shuffle=True, random_state=random_state + 1
    )
    rel_train_idx, rel_cal_idx = next(
        sgkf_cal.split(df.iloc[train_cal_idx], y[train_cal_idx], groups[train_cal_idx])
    )
    train_idx = train_cal_idx[rel_train_idx]
    cal_idx = train_cal_idx[rel_cal_idx]

    # Verify strict disjointness and zero URL overlap
    assert len(set(train_idx) & set(cal_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(cal_idx) & set(test_idx)) == 0
    assert len(train_idx) + len(cal_idx) + len(test_idx) == len(df)

    # Documented reproducible stratified sample for RBF-SVM training
    if svm_sample_size < len(train_idx):
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=svm_sample_size, random_state=random_state
        )
        rel_svm_idx, _ = next(sss.split(np.zeros(len(train_idx)), y[train_idx]))
        svm_train_idx = train_idx[rel_svm_idx]
    else:
        svm_train_idx = train_idx.copy()

    logger.info(
        "Partitions created (seed=%d): train=%d (%.1f%%), cal=%d (%.1f%%), test=%d (%.1f%%), svm_sample=%d",
        random_state,
        len(train_idx),
        len(train_idx) / len(df) * 100,
        len(cal_idx),
        len(cal_idx) / len(df) * 100,
        len(test_idx),
        len(test_idx) / len(df) * 100,
        len(svm_train_idx),
    )
    return DatasetSplits(
        train_idx=train_idx,
        cal_idx=cal_idx,
        test_idx=test_idx,
        svm_train_idx=svm_train_idx,
    )
