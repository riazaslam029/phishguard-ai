"""Offline multi-URL batch triage scanner (URL-only ML + Conformal + Anomaly + BrandShield + Forensics)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from phishguard.inference import scan_url
from phishguard.url_forensics import analyze_url_forensics


@dataclass
class BatchScanReport:
    """Structured result for batch offline URL triage."""

    total_submitted: int
    valid_count: int
    invalid_count: int
    predicted_phishing_count: int
    predicted_legitimate_count: int
    brandshield_flagged_count: int
    anomaly_outlier_count: int
    results_df: pd.DataFrame


def scan_urls_batch(
    raw_urls: list[str],
    model_key: str = "xgboost",
    alpha: float = 0.05,
    mondrian: bool = False,
    max_urls: int = 50,
) -> BatchScanReport:
    """Safely triage a batch of URLs offline without network calls."""
    cleaned = [u.strip() for u in raw_urls if isinstance(u, str) and u.strip()]
    if len(cleaned) > max_urls:
        raise ValueError(f"Batch size ({len(cleaned)}) exceeds maximum limit of {max_urls} URLs.")

    rows: list[dict[str, Any]] = []
    valid_cnt = 0
    invalid_cnt = 0
    phish_cnt = 0
    legit_cnt = 0
    bs_flagged = 0
    anom_cnt = 0

    for u in cleaned:
        try:
            res = scan_url(
                raw_url=u,
                model_key=model_key,
                alpha=alpha,
                mondrian=mondrian,
                compute_shap=False,
            )
            forensics = analyze_url_forensics(res.validation.normalized_url)
            valid_cnt += 1
            if res.predicted_label == 0:
                phish_cnt += 1
            else:
                legit_cnt += 1
            if res.is_structural_anomaly:
                anom_cnt += 1
            bs = res.brandshield
            if bs and bs.risk_level in ("Medium", "High"):
                bs_flagged += 1

            rows.append(
                {
                    "url": res.validation.normalized_url,
                    "valid": True,
                    "prediction": res.predicted_class_name,
                    "risk_score_0_100": round(res.risk_score_0_100, 2),
                    "risk_tier": res.risk_tier,
                    "conformal_set": res.conformal_set_label,
                    "anomaly_score": round(res.anomaly_score, 4),
                    "structural_outlier": res.is_structural_anomaly,
                    "brandshield_brand": bs.detected_brand if bs else None,
                    "brandshield_risk": bs.risk_level if bs else "Low",
                    "host_entropy": forensics.hostname_entropy,
                    "is_shortener": forensics.is_url_shortener,
                    "distribution_shift": res.distribution_shift_status,
                    "error": "",
                }
            )
        except ValueError as exc:
            invalid_cnt += 1
            rows.append(
                {
                    "url": u,
                    "valid": False,
                    "prediction": "Invalid",
                    "risk_score_0_100": None,
                    "risk_tier": "Rejected",
                    "conformal_set": "-",
                    "anomaly_score": None,
                    "structural_outlier": None,
                    "brandshield_brand": None,
                    "brandshield_risk": "-",
                    "host_entropy": None,
                    "is_shortener": None,
                    "distribution_shift": "-",
                    "error": str(exc),
                }
            )

    df = pd.DataFrame(rows)
    return BatchScanReport(
        total_submitted=len(cleaned),
        valid_count=valid_cnt,
        invalid_count=invalid_cnt,
        predicted_phishing_count=phish_cnt,
        predicted_legitimate_count=legit_cnt,
        brandshield_flagged_count=bs_flagged,
        anomaly_outlier_count=anom_cnt,
        results_df=df,
    )
