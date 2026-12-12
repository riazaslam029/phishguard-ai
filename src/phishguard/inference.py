"""Unified, safe offline and hybrid inference pipeline for PhishGuard AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd

from phishguard.anomaly import compute_anomaly_score
from phishguard.brandshield import BrandShieldResult, analyze_brand_impersonation
from phishguard.config import ADVANCED_MODELS_DIR, HYBRID_MODELS_DIR
from phishguard.explainability import explain_url_instance
from phishguard.features import (
    HYBRID_FEATURES,
    URL_ONLY_FEATURES,
    URLValidationResult,
    extract_url_dataframe,
    validate_feature_schema,
    validate_url,
)
from phishguard.hybrid_modeling import explain_hybrid_instance, load_saved_hybrid_pipeline
from phishguard.modeling import load_saved_url_pipeline, predict_url_features
from phishguard.safe_fetcher import SafeFetchResult, safe_fetch_html
from phishguard.webpage_features import HybridExtractionResult, extract_hybrid_features


@dataclass
class ScanResult:
    """Complete structured response from URL-only offline scanning."""

    validation: URLValidationResult
    model_key: str
    model_display_name: str
    features_df: pd.DataFrame
    predicted_label: int
    predicted_class_name: str
    raw_prob_legitimate: float
    raw_prob_phishing: float
    calibrated_prob_phishing: float
    risk_score_0_100: float
    risk_tier: str
    conformal_alpha: float
    conformal_mondrian: bool
    conformal_set: tuple[int, ...]
    conformal_set_label: str
    conformal_status: str
    anomaly_score: float
    is_structural_anomaly: bool
    shap_explanation: dict[str, Any]
    distribution_shift_status: str = "in_distribution"
    brandshield: BrandShieldResult | None = None


@dataclass
class HybridScanResult:
    """Structured response from Hybrid (URL + Safe Static HTML) scanning."""

    validation: URLValidationResult
    extraction: HybridExtractionResult
    hybrid_available: bool
    unavailable_reason: str
    model_key: str
    model_display_name: str
    predicted_label: int | None
    predicted_class_name: str | None
    raw_prob_legitimate: float | None
    raw_prob_phishing: float | None
    calibrated_prob_phishing: float | None
    risk_score_0_100: float | None
    risk_tier: str | None
    conformal_alpha: float
    conformal_mondrian: bool
    conformal_set: tuple[int, ...] | None
    conformal_set_label: str
    conformal_status: str
    anomaly_score: float
    is_structural_anomaly: bool
    distribution_shift_status: str
    shap_explanation: dict[str, Any]
    brandshield: BrandShieldResult | None = None


def _format_conformal_set(pred_set: tuple[int, ...]) -> tuple[str, str]:
    if pred_set == (0,):
        return "{Phishing}", "Certain Singleton (Phishing)"
    if pred_set == (1,):
        return "{Legitimate}", "Certain Singleton (Legitimate)"
    if len(pred_set) == 2:
        return "{Phishing, Legitimate}", "Ambiguous — Manual Review Recommended"
    return "{}", "Empty Set (High Disagreement / Out-of-Distribution)"


def _risk_tier(score: float) -> str:
    if score >= 75.0:
        return "Critical Risk"
    if score >= 50.0:
        return "High Risk"
    if score >= 25.0:
        return "Moderate / Uncertain"
    return "Low Risk"


def classify_distribution_shift(
    normalized_url: str,
    is_structural_anomaly: bool,
    fetch_failed: bool = False,
) -> str:
    """Distinguish in-distribution, path-shifted, OOD, and failed-fetch inputs."""
    if fetch_failed:
        return "webpage_fetch_unavailable"
    parsed_u = urlparse(normalized_url)
    has_path_or_query = bool((parsed_u.path and parsed_u.path != "") or parsed_u.query)
    if is_structural_anomaly:
        return "out_of_distribution"
    if has_path_or_query:
        return "path_distribution_shift"
    return "in_distribution"


def scan_url(
    raw_url: str,
    model_key: str = "xgboost",
    alpha: float = 0.05,
    mondrian: bool = False,
    compute_shap: bool = True,
) -> ScanResult:
    """Validate and scan a pasted URL using saved URL-only pipeline, conformal & SHAP."""
    val = validate_url(raw_url)
    if not val.is_valid:
        raise ValueError(val.error_message)

    features_df = extract_url_dataframe([val.normalized_url])
    pipe, meta = load_saved_url_pipeline(model_key)

    p_legit = float(predict_url_features(pipe, features_df)[0])
    p_phish_raw = float(1.0 - p_legit)
    pred_label = 1 if p_legit >= 0.5 else 0
    pred_name = "Legitimate" if pred_label == 1 else "Phishing"

    all_cals_path = ADVANCED_MODELS_DIR / "conformal_calibrators_all.joblib"
    single_cal_path = ADVANCED_MODELS_DIR / "conformal_calibrator.joblib"
    calibrator = None
    if all_cals_path.exists():
        all_cals = joblib.load(all_cals_path)
        calibrator = all_cals.get(model_key)
    if calibrator is None and single_cal_path.exists():
        calibrator = joblib.load(single_cal_path)

    if calibrator is not None:
        p_phish_cal = float(calibrator.predict_calibrated_phishing_prob(np.array([p_legit]))[0])
        risk_score = float(calibrator.predict_risk_score(np.array([p_legit]))[0])
        c_set = calibrator.predict_sets(np.array([p_legit]), alpha=alpha, mondrian=mondrian)[0]
    else:
        p_phish_cal = p_phish_raw
        risk_score = round(p_phish_raw * 100.0, 2)
        c_set = (pred_label,)

    c_label, c_status = _format_conformal_set(c_set)

    iso_path = ADVANCED_MODELS_DIR / "isolation_forest.joblib"
    if iso_path.exists():
        iso_pipe = joblib.load(iso_path)
        anom_scores, anom_flags = compute_anomaly_score(
            iso_pipe, features_df[URL_ONLY_FEATURES].to_numpy(dtype=np.float64)
        )
        anom_score = float(anom_scores[0])
        is_anom = bool(anom_flags[0])
    else:
        anom_score = 0.0
        is_anom = False

    shap_res: dict[str, Any] = {}
    if compute_shap:
        bg_path = ADVANCED_MODELS_DIR / "shap_background.joblib"
        bg_arr = (
            joblib.load(bg_path)
            if bg_path.exists()
            else features_df[URL_ONLY_FEATURES].to_numpy(dtype=np.float64)
        )
        shap_res = explain_url_instance(pipe, model_key, features_df, bg_arr)

    shift_status = classify_distribution_shift(val.normalized_url, is_anom, fetch_failed=False)
    bs_res = analyze_brand_impersonation(val.normalized_url)

    return ScanResult(
        validation=val,
        model_key=model_key,
        model_display_name=meta.get("display_name", model_key),
        features_df=features_df,
        predicted_label=pred_label,
        predicted_class_name=pred_name,
        raw_prob_legitimate=p_legit,
        raw_prob_phishing=p_phish_raw,
        calibrated_prob_phishing=p_phish_cal,
        risk_score_0_100=risk_score,
        risk_tier=_risk_tier(risk_score),
        conformal_alpha=alpha,
        conformal_mondrian=mondrian,
        conformal_set=c_set,
        conformal_set_label=c_label,
        conformal_status=c_status,
        anomaly_score=anom_score,
        is_structural_anomaly=is_anom,
        shap_explanation=shap_res,
        distribution_shift_status=shift_status,
        brandshield=bs_res,
    )


def scan_url_hybrid(
    raw_url: str,
    model_key: str = "xgboost",
    alpha: float = 0.05,
    mondrian: bool = False,
    compute_shap: bool = True,
    fetcher: Callable[..., SafeFetchResult] = safe_fetch_html,
) -> HybridScanResult:
    """Safely fetch static HTML (when explicitly invoked) and run the 46-feature Hybrid model.

    Never fabricates missing webpage features: if fetching fails or required hybrid artifacts
    are missing, returns `hybrid_available=False` with a clear diagnostic reason.
    """
    val = validate_url(raw_url)
    if not val.is_valid:
        raise ValueError(val.error_message)

    bs_res = analyze_brand_impersonation(val.normalized_url)
    extraction = extract_hybrid_features(val.normalized_url, fetcher=fetcher)

    # URL-only structural anomaly check (uses URL-only Isolation Forest)
    url_df = pd.DataFrame([extraction.url_features], columns=URL_ONLY_FEATURES)
    iso_path = ADVANCED_MODELS_DIR / "isolation_forest.joblib"
    if iso_path.exists():
        iso_pipe = joblib.load(iso_path)
        anom_scores, anom_flags = compute_anomaly_score(
            iso_pipe, url_df[URL_ONLY_FEATURES].to_numpy(dtype=np.float64)
        )
        anom_score = float(anom_scores[0])
        is_anom = bool(anom_flags[0])
    else:
        anom_score = 0.0
        is_anom = False

    if not extraction.fetch_result.success or extraction.hybrid_features_df is None:
        return HybridScanResult(
            validation=val,
            extraction=extraction,
            hybrid_available=False,
            unavailable_reason=extraction.fetch_result.error_reason or "Webpage retrieval failed.",
            model_key=model_key,
            model_display_name=model_key,
            predicted_label=None,
            predicted_class_name=None,
            raw_prob_legitimate=None,
            raw_prob_phishing=None,
            calibrated_prob_phishing=None,
            risk_score_0_100=None,
            risk_tier=None,
            conformal_alpha=alpha,
            conformal_mondrian=mondrian,
            conformal_set=None,
            conformal_set_label="Unavailable",
            conformal_status="Hybrid scan could not run without static HTML features; switch to URL-Only Scan.",
            anomaly_score=anom_score,
            is_structural_anomaly=is_anom,
            distribution_shift_status="webpage_fetch_unavailable",
            shap_explanation={},
            brandshield=bs_res,
        )

    try:
        pipe, meta = load_saved_hybrid_pipeline(model_key)
    except FileNotFoundError as exc:
        return HybridScanResult(
            validation=val,
            extraction=extraction,
            hybrid_available=False,
            unavailable_reason=str(exc),
            model_key=model_key,
            model_display_name=model_key,
            predicted_label=None,
            predicted_class_name=None,
            raw_prob_legitimate=None,
            raw_prob_phishing=None,
            calibrated_prob_phishing=None,
            risk_score_0_100=None,
            risk_tier=None,
            conformal_alpha=alpha,
            conformal_mondrian=mondrian,
            conformal_set=None,
            conformal_set_label="Unavailable",
            conformal_status="Hybrid model not trained yet; run `python -m phishguard.hybrid_modeling`.",
            anomaly_score=anom_score,
            is_structural_anomaly=is_anom,
            distribution_shift_status=classify_distribution_shift(val.normalized_url, is_anom, False),
            shap_explanation={},
            brandshield=bs_res,
        )

    df_hyb = extraction.hybrid_features_df
    validate_feature_schema(df_hyb, HYBRID_FEATURES)
    p_legit = float(pipe.predict_proba(df_hyb.to_numpy(dtype=np.float64))[:, 1][0])
    p_phish_raw = float(1.0 - p_legit)
    pred_label = 1 if p_legit >= 0.5 else 0
    pred_name = "Legitimate" if pred_label == 1 else "Phishing"

    cal_path = HYBRID_MODELS_DIR / "conformal_calibrators_hybrid.joblib"
    calibrator = None
    if cal_path.exists():
        cals = joblib.load(cal_path)
        calibrator = cals.get(model_key)

    if calibrator is not None:
        p_phish_cal = float(calibrator.predict_calibrated_phishing_prob(np.array([p_legit]))[0])
        risk_score = float(calibrator.predict_risk_score(np.array([p_legit]))[0])
        c_set = calibrator.predict_sets(np.array([p_legit]), alpha=alpha, mondrian=mondrian)[0]
        c_label, c_status = _format_conformal_set(c_set)
    else:
        p_phish_cal = None
        risk_score = None
        c_set = None
        c_label = "Unavailable"
        c_status = "No compatible conformal calibrator found for this hybrid model."

    shap_res: dict[str, Any] = {}
    if compute_shap:
        bg_path = HYBRID_MODELS_DIR / "shap_background_hybrid.joblib"
        bg_arr = (
            joblib.load(bg_path)
            if bg_path.exists()
            else df_hyb[HYBRID_FEATURES].to_numpy(dtype=np.float64)
        )
        shap_res = explain_hybrid_instance(pipe, model_key, df_hyb, bg_arr)

    return HybridScanResult(
        validation=val,
        extraction=extraction,
        hybrid_available=True,
        unavailable_reason="",
        model_key=model_key,
        model_display_name=meta.get("display_name", model_key),
        predicted_label=pred_label,
        predicted_class_name=pred_name,
        raw_prob_legitimate=p_legit,
        raw_prob_phishing=p_phish_raw,
        calibrated_prob_phishing=p_phish_cal,
        risk_score_0_100=risk_score,
        risk_tier=_risk_tier(risk_score) if risk_score is not None else "Uncalibrated",
        conformal_alpha=alpha,
        conformal_mondrian=mondrian,
        conformal_set=c_set,
        conformal_set_label=c_label,
        conformal_status=c_status,
        anomaly_score=anom_score,
        is_structural_anomaly=is_anom,
        distribution_shift_status=classify_distribution_shift(val.normalized_url, is_anom, False),
        shap_explanation=shap_res,
        brandshield=bs_res,
    )
