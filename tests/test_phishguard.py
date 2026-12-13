"""Comprehensive unit, integration, API, security, and Streamlit smoke tests for PhishGuard AI."""

from __future__ import annotations

import asyncio
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from phishguard.config import (
    ADVANCED_MODELS_DIR,
    FULL_MODELS_DIR,
    METRICS_DIR,
    PROJECT_ROOT,
    RAW_DATASET_PATH,
    URL_MODELS_DIR,
)
from phishguard.data_loader import inspect_raw_dataset, load_raw_dataset
from phishguard.features import (
    FULL_RESEARCH_FEATURES,
    LEAKAGE_FEATURES,
    URL_ONLY_FEATURES,
    extract_url_dataframe,
    extract_url_features,
    validate_feature_schema,
    validate_url,
)


def test_url_validation_accepts_safe_urls() -> None:
    res_https = validate_url("https://www.southbankmosaics.com/about?id=1")
    assert res_https.is_valid
    assert res_https.scheme == "https"
    assert res_https.hostname == "www.southbankmosaics.com"

    res_ip = validate_url("http://198.98.58.123/login")
    assert res_ip.is_valid
    assert res_ip.hostname == "198.98.58.123"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "example.com",
        "https://example .com/test",
        "https://example.com/\x00bad",
        "https://" + ("a" * 2050) + ".com",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///C:/Windows/System32",
        "ftp://files.example.com/archive.zip",
        "https://",
        "https://localhost",
        "https://example.com:99999/login",
    ],
)
def test_url_validation_rejects_invalid_and_unsafe(bad_url: str) -> None:
    res = validate_url(bad_url)
    assert not res.is_valid
    assert len(res.error_message) > 0


def test_url_validation_sanitizes_html_in_hostname_errors() -> None:
    res = validate_url("https://<script>alert(1)</script>.com")
    assert not res.is_valid
    assert "<script>" not in res.error_message


def test_deterministic_url_extractor_schema_and_values() -> None:
    url = "http://43.134.167.94/signin?a=1&b=2%20test"
    f1 = extract_url_features(url)
    f2 = extract_url_features(url)
    assert f1 == f2
    assert list(f1.keys()) == URL_ONLY_FEATURES
    assert f1["IsDomainIP"] == 1
    assert f1["IsHTTPS"] == 0
    assert f1["NoOfQMarkInURL"] == 1
    assert f1["NoOfEqualsInURL"] == 2
    assert f1["NoOfAmpersandInURL"] == 1
    assert f1["HasObfuscation"] == 1
    assert f1["NoOfObfuscatedChar"] == 3

    df_out = extract_url_dataframe([url, "https://www.python.org"])
    validate_feature_schema(df_out, URL_ONLY_FEATURES)
    assert df_out.shape == (2, len(URL_ONLY_FEATURES))


def test_feature_schema_validation_rejects_wrong_order_or_nan() -> None:
    df_out = extract_url_dataframe(["https://www.python.org"])
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_feature_schema(df_out[list(reversed(URL_ONLY_FEATURES))], URL_ONLY_FEATURES)
    bad_df = df_out.copy()
    bad_df.loc[0, "URLLength"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_feature_schema(bad_df, URL_ONLY_FEATURES)


def test_no_leakage_in_pipeline_feature_sets() -> None:
    for bad_col in LEAKAGE_FEATURES + ["FILENAME", "URL", "Domain", "TLD", "Title", "label"]:
        assert bad_col not in URL_ONLY_FEATURES
        assert bad_col not in FULL_RESEARCH_FEATURES


def test_dataset_and_splits_disjoint_and_zero_url_overlap() -> None:
    if not RAW_DATASET_PATH.exists() or not (METRICS_DIR / "splits_indices.npz").exists():
        pytest.skip("Raw dataset or split indices not available.")

    df = load_raw_dataset(auto_download=False)
    audit = inspect_raw_dataset(df)
    assert audit["n_rows"] == 235_795
    assert audit["n_cols"] == 56
    assert audit["missing_total"] == 0

    splits = np.load(METRICS_DIR / "splits_indices.npz")
    tr, cal, te = splits["train_idx"], splits["cal_idx"], splits["test_idx"]
    assert len(set(tr) & set(cal)) == 0
    assert len(set(tr) & set(te)) == 0
    assert len(set(cal) & set(te)) == 0
    assert len(tr) + len(cal) + len(te) == len(df)

    urls = df["URL"].astype(str).str.strip().str.lower().to_numpy()
    assert len(set(urls[tr]) & set(urls[te])) == 0
    assert len(set(urls[cal]) & set(urls[te])) == 0


def test_end_to_end_saved_models_shap_conformal_and_anomaly() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("Trained models not yet generated.")

    from phishguard.inference import scan_url

    legit_scan = scan_url("https://www.python.org", model_key="xgboost", alpha=0.05)
    assert legit_scan.validation.is_valid
    assert legit_scan.predicted_label == 1
    assert 0.0 <= legit_scan.risk_score_0_100 < 20.0
    assert len(legit_scan.shap_explanation["contributions"]) == len(URL_ONLY_FEATURES)

    phish_scan = scan_url(
        "http://198.98.58.123/secure-login/verify.php?user=123&token=abc%20def",
        model_key="logistic_regression",
        alpha=0.10,
        mondrian=True,
    )
    assert phish_scan.validation.is_valid
    assert phish_scan.predicted_label == 0
    assert phish_scan.conformal_mondrian is True
    assert phish_scan.risk_score_0_100 > legit_scan.risk_score_0_100
    assert isinstance(phish_scan.is_structural_anomaly, bool)
    assert isinstance(phish_scan.anomaly_score, float)

    for mk in (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "svm",
        "gradient_boosting",
        "xgboost",
    ):
        res = scan_url("https://www.southbankmosaics.com", model_key=mk, alpha=0.05, compute_shap=True)
        assert res.predicted_label == 1
        assert 0.0 <= res.risk_score_0_100 <= 100.0
        assert len(res.shap_explanation["contributions"]) == len(URL_ONLY_FEATURES)


def test_conformal_coverage_and_threshold_bounds() -> None:
    cal_path = ADVANCED_MODELS_DIR / "conformal_calibrators_all.joblib"
    if not cal_path.exists():
        pytest.skip("Conformal calibrators not yet generated.")

    cals = joblib.load(cal_path)
    xgb_cal = cals["xgboost"]
    q_01, _ = xgb_cal.get_threshold(0.01)
    q_10, _ = xgb_cal.get_threshold(0.10)
    assert q_01 >= q_10

    with pytest.raises(ValueError, match="alpha"):
        xgb_cal.get_threshold(0.99)

    conf_df = pd.read_csv(METRICS_DIR / "conformal_evaluation.csv")
    row_05 = conf_df[(conf_df["alpha"] == 0.05) & (conf_df["mondrian"] == False)].iloc[0]
    assert row_05["empirical_coverage"] >= 0.94


def test_all_six_models_evaluated_and_artifacts_present() -> None:
    url_metrics_path = METRICS_DIR / "metrics_url_only.json"
    full_metrics_path = METRICS_DIR / "metrics_full_feature.json"
    if not url_metrics_path.exists() or not full_metrics_path.exists():
        pytest.skip("Evaluation JSONs not yet generated.")

    url_metrics = json.loads(url_metrics_path.read_text(encoding="utf-8"))
    full_metrics = json.loads(full_metrics_path.read_text(encoding="utf-8"))
    assert len(url_metrics) == 6
    assert len(full_metrics) == 6

    expected_keys = {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "svm",
        "gradient_boosting",
        "xgboost",
    }
    assert {r["model_key"] for r in url_metrics} == expected_keys
    assert {r["model_key"] for r in full_metrics} == expected_keys
    for k in expected_keys:
        assert (URL_MODELS_DIR / f"{k}.joblib").exists()
        assert (FULL_MODELS_DIR / f"{k}.joblib").exists()


def test_api_endpoints_direct_asgi() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("Models not yet trained.")

    from phishguard.api import app

    async def _call(method: str, path: str, body: bytes = b"", query: bytes = b""):
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": query,
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }
        sent = []
        body_sent = False

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg):
            sent.append(msg)

        await app(scope, receive, send)
        status = sent[0]["status"]
        payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return status, payload

    st_idx, html = asyncio.run(_call("GET", "/"))
    assert st_idx == 200
    assert b"PHISHGUARD AI" in html

    st_ov, ov_raw = asyncio.run(_call("GET", "/api/overview"))
    assert st_ov == 200
    ov = json.loads(ov_raw)
    assert ov["dataset_audit"]["n_rows"] == 235_795

    st_bad, _ = asyncio.run(
        _call("POST", "/api/scan", json.dumps({"url": "javascript:alert(1)"}).encode())
    )
    assert st_bad == 400

    st_ok, ok_raw = asyncio.run(
        _call(
            "POST",
            "/api/scan",
            json.dumps({"url": "https://www.southbankmosaics.com", "model_key": "xgboost", "alpha": 0.05}).encode(),
        )
    )
    assert st_ok == 200
    scan_json = json.loads(ok_raw)
    assert scan_json["predicted_label"] == 1

    st_trav, _ = asyncio.run(_call("GET", "/figures/..%2Fsecret.png"))
    assert st_trav in (400, 404)

    for api_path, q in [
        ("/api/laboratory", b"pipeline=url_only"),
        ("/api/laboratory", b"pipeline=full_feature"),
        ("/api/xai", b""),
        ("/api/conformal", b"model=xgboost&alpha=0.05&mondrian=true"),
        ("/api/dataset", b""),
        ("/api/anomaly", b""),
    ]:
        st, raw = asyncio.run(_call("GET", api_path, query=q))
        assert st == 200
        assert len(raw) > 10


def test_streamlit_eight_pages_smoke() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("Models not yet trained.")

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    for page in (
        "1. Security Overview",
        "2. URL Scanner",
        "3. Model Laboratory",
        "4. Explainable AI",
        "5. Reliability Center",
        "6. Dataset Explorer",
        "7. Threat Intelligence / Anomaly Analysis",
        "8. Research & Methodology",
    ):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
