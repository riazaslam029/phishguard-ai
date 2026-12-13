"""Sanitized JSON and Markdown security incident audit export utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from phishguard.inference import HybridScanResult, ScanResult
from phishguard.url_forensics import URLForensicsReport


def build_scan_audit_payload(
    scan: ScanResult | HybridScanResult,
    forensics: URLForensicsReport | None = None,
) -> dict[str, Any]:
    """Build a structured, JSON-serializable audit dictionary for a completed scan."""
    is_hybrid = isinstance(scan, HybridScanResult)
    bs = scan.brandshield

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scanner_mode": "hybrid" if is_hybrid else "url_only",
        "url": scan.validation.normalized_url,
        "hostname": scan.validation.hostname,
        "model_key": scan.model_key,
        "model_display_name": scan.model_display_name,
        "predicted_label": scan.predicted_label,
        "predicted_class_name": scan.predicted_class_name,
        "raw_prob_phishing": scan.raw_prob_phishing,
        "calibrated_prob_phishing": scan.calibrated_prob_phishing,
        "risk_score_0_100": scan.risk_score_0_100,
        "risk_tier": scan.risk_tier,
        "conformal_alpha": scan.conformal_alpha,
        "conformal_mondrian": scan.conformal_mondrian,
        "conformal_set": scan.conformal_set_label,
        "conformal_status": scan.conformal_status,
        "anomaly_score": scan.anomaly_score,
        "is_structural_anomaly": scan.is_structural_anomaly,
        "distribution_shift_status": scan.distribution_shift_status,
        "top_shap_drivers": [
            {
                "feature": c["feature"],
                "value": c["value"],
                "shap_phishing": round(float(c["shap_phishing"]), 5),
                "direction": c["direction"],
            }
            for c in (scan.shap_explanation.get("contributions", [])[:8] if scan.shap_explanation else [])
        ],
        "brandshield": (
            {
                "detected_brand": bs.detected_brand,
                "is_official_domain": bs.is_official_domain,
                "registrable_domain": bs.registrable_domain,
                "similarity_score": bs.similarity_score,
                "risk_level": bs.risk_level,
                "detected_techniques": list(bs.detected_techniques),
                "evidence": list(bs.evidence),
                "disclaimer": bs.disclaimer,
            }
            if bs is not None
            else None
        ),
        "forensics": (
            {
                "hostname_entropy": forensics.hostname_entropy,
                "path_query_entropy": forensics.path_query_entropy,
                "path_depth": forensics.path_depth,
                "query_param_count": forensics.query_param_count,
                "is_url_shortener": forensics.is_url_shortener,
                "has_non_standard_port": forensics.has_non_standard_port,
                "findings": list(forensics.findings),
            }
            if forensics is not None
            else None
        ),
    }
    return payload


def build_scan_audit_markdown(
    scan: ScanResult | HybridScanResult,
    forensics: URLForensicsReport | None = None,
) -> str:
    """Render a concise Markdown security audit report for a scan."""
    data = build_scan_audit_payload(scan, forensics)
    lines = [
        "# PhishGuard AI — Security Inspection Report",
        f"- **Generated (UTC):** `{data['generated_at_utc']}`",
        f"- **Mode:** `{data['scanner_mode']}` | **Model:** `{data['model_display_name']}`",
        f"- **Inspected URL:** `{data['url']}`",
        f"- **Prediction:** `{data['predicted_class_name']}` (Risk Score: `{data['risk_score_0_100']}` / 100, Tier: `{data['risk_tier']}`)",
        f"- **Conformal Set (alpha={data['conformal_alpha']}):** `{data['conformal_set']}` — {data['conformal_status']}",
        f"- **Isolation Forest:** Outlier=`{data['is_structural_anomaly']}` (Score: `{data['anomaly_score']:+.4f}`)",
        f"- **Distribution Shift Status:** `{data['distribution_shift_status']}`",
        "",
        "## Top SHAP Feature Contributions",
    ]
    for drv in data["top_shap_drivers"]:
        lines.append(f"- `{drv['feature']} = {drv['value']}` -> `{drv['shap_phishing']:+.4f}` ({drv['direction']})")

    if data["brandshield"]:
        bs = data["brandshield"]
        lines.extend(
            [
                "",
                "## BrandShield Analysis (Rule-Based)",
                f"- **Brand:** `{bs['detected_brand']}` | **Official Domain:** `{bs['is_official_domain']}` | **Risk:** `{bs['risk_level']}`",
                f"- **Registrable Domain:** `{bs['registrable_domain']}`",
            ]
        )
        for ev in bs["evidence"]:
            lines.append(f"- {ev}")
        lines.append(f"- *{bs['disclaimer']}*")

    if data["forensics"]:
        fr = data["forensics"]
        lines.extend(
            [
                "",
                "## URL Lexical Forensics",
                f"- **Hostname Entropy:** `{fr['hostname_entropy']}` bits/char | **Path Depth:** `{fr['path_depth']}` | **Query Params:** `{fr['query_param_count']}`",
            ]
        )
        for f_txt in fr["findings"]:
            lines.append(f"- {f_txt}")

    return "\n".join(lines) + "\n"


def serialize_audit_json(
    scan: ScanResult | HybridScanResult,
    forensics: URLForensicsReport | None = None,
) -> str:
    """Return pretty-printed JSON report string."""
    return json.dumps(build_scan_audit_payload(scan, forensics), indent=2)
