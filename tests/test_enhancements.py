"""Unit & integration tests for URL forensics, offline batch triage, audit exports, API endpoints, and enhanced UI."""

from __future__ import annotations

import asyncio
import json

import pytest

from phishguard.audit_export import build_scan_audit_markdown, serialize_audit_json
from phishguard.batch_scanner import scan_urls_batch
from phishguard.config import PROJECT_ROOT, URL_MODELS_DIR
from phishguard.url_forensics import analyze_url_forensics, shannon_entropy


def test_url_forensics_lexical_signals() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("abcd") == 2.0

    clean = analyze_url_forensics("https://www.southbankmosaics.com")
    assert not clean.is_url_shortener
    assert not clean.has_non_standard_port
    assert not clean.has_userinfo_at
    assert clean.suspicious_file_extension is None
    assert clean.path_depth == 0
    assert clean.query_param_count == 0

    short = analyze_url_forensics("https://bit.ly/3xSample")
    assert short.is_url_shortener is True

    risky = analyze_url_forensics("https://user@example.com:8443/dl/setup.exe?a=1&b=2&c=3&d=4")
    assert risky.has_non_standard_port is True
    assert risky.explicit_port == 8443
    assert risky.has_userinfo_at is True
    assert risky.suspicious_file_extension == ".exe"
    assert risky.path_depth == 2
    assert risky.query_param_count == 4
    assert len(risky.findings) >= 4


def test_batch_scanner_offline_triage_and_limits() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("Trained URL-only models not present.")

    urls = [
        "https://www.southbankmosaics.com",
        "http://43.134.167.94/servicelogin?passive=1209600&continue=https://accounts.google.com/",
        "https://paypa1-secure.attacker-verify.com/login",
        "javascript:alert(1)",
    ]
    report = scan_urls_batch(urls, model_key="xgboost", alpha=0.05, max_urls=10)
    assert report.total_submitted == 4
    assert report.valid_count == 3
    assert report.invalid_count == 1
    assert report.predicted_phishing_count >= 1
    assert report.brandshield_flagged_count >= 1
    assert list(report.results_df.columns) == [
        "url",
        "valid",
        "prediction",
        "risk_score_0_100",
        "risk_tier",
        "conformal_set",
        "anomaly_score",
        "structural_outlier",
        "brandshield_brand",
        "brandshield_risk",
        "host_entropy",
        "is_shortener",
        "distribution_shift",
        "error",
    ]
    invalid_row = report.results_df[report.results_df["valid"] == False].iloc[0]
    assert invalid_row["prediction"] == "Invalid"
    assert bool(invalid_row["error"])

    with pytest.raises(ValueError, match="maximum limit"):
        scan_urls_batch(["https://example.com"] * 5, max_urls=3)


def test_audit_export_markdown_and_json() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("Trained URL-only models not present.")

    from phishguard.inference import scan_url

    scan = scan_url("https://paypa1-secure.attacker-verify.com/login", model_key="xgboost", alpha=0.05)
    forensics = analyze_url_forensics(scan.validation.normalized_url)

    md = build_scan_audit_markdown(scan, forensics)
    assert "# PhishGuard AI — Security Inspection Report" in md
    assert "## Top SHAP Feature Contributions" in md
    assert "## BrandShield Analysis (Rule-Based)" in md
    assert "## URL Lexical Forensics" in md

    parsed = json.loads(serialize_audit_json(scan, forensics))
    assert parsed["scanner_mode"] == "url_only"
    assert parsed["brandshield"]["detected_brand"] == "PayPal"
    assert parsed["forensics"]["path_depth"] == 1
    assert len(parsed["top_shap_drivers"]) > 0


def test_api_new_endpoints_and_forensics() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("Trained URL-only models not present.")

    from phishguard.api import app

    async def _call(method: str, path: str, body: bytes = b"") -> tuple[int, bytes]:
        sent: list[dict] = []
        done = False

        async def receive() -> dict:
            nonlocal done
            if not done:
                done = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg: dict) -> None:
            sent.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        await app(scope, receive, send)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return status, payload

    st_h, raw_h = asyncio.run(_call("GET", "/api/health"))
    assert st_h == 200
    health = json.loads(raw_h)
    assert health["status"] == "ok"
    assert "xgboost" in health["url_only_models"]
    assert health["monitored_brands_count"] >= 5
    assert health["conformal_ready"] is True
    assert health["isolation_forest_ready"] is True

    st_b, raw_b = asyncio.run(_call("GET", "/api/brands"))
    assert st_b == 200
    brands = json.loads(raw_b)
    assert any(item["brand"] == "PayPal" for item in brands["brands"])

    st_s, raw_s = asyncio.run(
        _call("POST", "/api/scan", json.dumps({"url": "https://bit.ly/3xSample", "model_key": "xgboost"}).encode())
    )
    assert st_s == 200
    scan_data = json.loads(raw_s)
    assert scan_data["forensics"]["is_url_shortener"] is True

    st_batch, raw_batch = asyncio.run(
        _call(
            "POST",
            "/api/scan_batch",
            json.dumps({"urls": ["https://www.southbankmosaics.com", "invalid://bad"]}).encode(),
        )
    )
    assert st_batch == 200
    batch_json = json.loads(raw_batch)
    assert batch_json["total_submitted"] == 2
    assert batch_json["valid_count"] == 1
    assert batch_json["invalid_count"] == 1

    st_empty, _ = asyncio.run(_call("POST", "/api/scan_batch", json.dumps({"urls": []}).encode()))
    assert st_empty == 400


def test_streamlit_enhancements_smoke() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("Models not yet trained.")

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Switch to Model Laboratory and select Pipeline C
    at.sidebar.radio[0].set_value("3. Model Laboratory").run()
    assert not at.exception
    at.radio[0].set_value("Pipeline C: Hybrid Live Scanner (19 URL + 27 Safe HTML Features)").run()
    assert not at.exception

    # Switch to Threat Intelligence and trigger batch triage
    at.sidebar.radio[0].set_value("7. Threat Intelligence / Anomaly Analysis").run()
    assert not at.exception
    if at.button:
        at.button[0].click().run()
        assert not at.exception
