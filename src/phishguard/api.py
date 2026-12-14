"""Lightweight Starlette/Uvicorn API server powering the custom HTML/Tailwind frontend."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route

from phishguard.batch_scanner import scan_urls_batch
from phishguard.brandshield import load_brand_registry
from phishguard.config import (
    ACADEMIC_META,
    ADVANCED_MODELS_DIR,
    FIGURES_DIR,
    HYBRID_MODELS_DIR,
    METRICS_DIR,
    PROJECT_ROOT,
    URL_MODELS_DIR,
)
from phishguard.conformal import evaluate_conformal_grid
from phishguard.data_loader import DATASET_ATTRIBUTION
from phishguard.inference import scan_url, scan_url_hybrid
from phishguard.modeling import MODEL_DISPLAY_NAMES
from phishguard.url_forensics import analyze_url_forensics

FRONTEND_HTML = PROJECT_ROOT / "frontend" / "index.html"
_SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_.-]+\.png$")


def _read_json(name: str) -> Any:
    p = METRICS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _read_csv_records(name: str) -> list[dict[str, Any]]:
    p = METRICS_DIR / name
    if not p.exists():
        return []
    return pd.read_csv(p).to_dict(orient="records")


async def index_page(request: Request) -> HTMLResponse | JSONResponse:
    if not FRONTEND_HTML.exists():
        return JSONResponse({"error": "frontend/index.html not found"}, status_code=404)
    return HTMLResponse(FRONTEND_HTML.read_text(encoding="utf-8"))


async def serve_figure(request: Request) -> FileResponse | JSONResponse:
    fname = request.path_params["filename"]
    if not _SAFE_FILENAME_RE.match(fname):
        return JSONResponse({"error": "Invalid figure filename"}, status_code=400)
    fpath = FIGURES_DIR / fname
    if not fpath.exists():
        return JSONResponse({"error": "Figure not found"}, status_code=404)
    return FileResponse(fpath)


async def api_overview(request: Request) -> JSONResponse:
    audit = _read_json("dataset_audit.json")
    url_metrics = _read_csv_records("metrics_url_only.csv")
    full_metrics = _read_csv_records("metrics_full_feature.csv")
    cal_eval = _read_json("calibration_evaluation.json")
    anom_eval = _read_json("anomaly_evaluation.json")
    selection = _read_json("model_selection_summary.json")
    return JSONResponse(
        {
            "academic": ACADEMIC_META,
            "attribution": DATASET_ATTRIBUTION,
            "dataset_audit": {
                "n_rows": audit.get("n_rows", 0),
                "n_cols": audit.get("n_cols", 0),
                "class_counts": audit.get("class_counts", {}),
                "class_percentages": audit.get("class_percentages", {}),
                "missing_total": audit.get("missing_total", 0),
                "duplicate_full_rows": audit.get("duplicate_full_rows", 0),
                "duplicate_urls": audit.get("duplicate_urls", 0),
            },
            "url_only_metrics": url_metrics,
            "full_feature_metrics": full_metrics,
            "calibration_evaluation": cal_eval,
            "anomaly_evaluation": anom_eval,
            "selection": selection,
            "models": MODEL_DISPLAY_NAMES,
        }
    )


def _serialize_brandshield(bs: Any) -> dict[str, Any] | None:
    if bs is None:
        return None
    return {
        "is_valid_host": bs.is_valid_host,
        "hostname": bs.hostname,
        "decoded_hostname": bs.decoded_hostname,
        "registrable_domain": bs.registrable_domain,
        "subdomain": bs.subdomain,
        "detected_brand": bs.detected_brand,
        "is_official_domain": bs.is_official_domain,
        "similarity_score": bs.similarity_score,
        "detected_techniques": list(bs.detected_techniques),
        "suspicious_keywords_found": list(bs.suspicious_keywords_found),
        "evidence": list(bs.evidence),
        "risk_level": bs.risk_level,
        "summary": bs.summary,
        "disclaimer": bs.disclaimer,
    }


def _serialize_forensics(normalized_url: str) -> dict[str, Any]:
    rep = analyze_url_forensics(normalized_url)
    return {
        "hostname_entropy": rep.hostname_entropy,
        "path_query_entropy": rep.path_query_entropy,
        "path_depth": rep.path_depth,
        "query_param_count": rep.query_param_count,
        "explicit_port": rep.explicit_port,
        "has_non_standard_port": rep.has_non_standard_port,
        "is_url_shortener": rep.is_url_shortener,
        "has_userinfo_at": rep.has_userinfo_at,
        "suspicious_file_extension": rep.suspicious_file_extension,
        "findings": list(rep.findings),
    }


async def api_scan(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)

    raw_url = str(body.get("url", ""))
    model_key = str(body.get("model_key", "xgboost"))
    try:
        alpha = float(body.get("alpha", 0.05))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Invalid significance level alpha."}, status_code=400)
    mondrian = bool(body.get("mondrian", False))
    compute_shap = bool(body.get("compute_shap", True))

    if model_key not in MODEL_DISPLAY_NAMES:
        return JSONResponse({"error": f"Unknown model_key '{model_key}'."}, status_code=400)
    if not 0.005 <= alpha <= 0.50:
        return JSONResponse({"error": "alpha must be between 0.005 and 0.50."}, status_code=400)

    try:
        res = scan_url(
            raw_url=raw_url,
            model_key=model_key,
            alpha=alpha,
            mondrian=mondrian,
            compute_shap=compute_shap,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)

    parsed_u = urlparse(res.validation.normalized_url)
    has_path_or_query = bool((parsed_u.path and parsed_u.path != "") or parsed_u.query)

    return JSONResponse(
        {
            "url": res.validation.normalized_url,
            "hostname": res.validation.hostname,
            "scheme": res.validation.scheme,
            "model_key": res.model_key,
            "model_display_name": res.model_display_name,
            "predicted_label": res.predicted_label,
            "predicted_class_name": res.predicted_class_name,
            "raw_prob_legitimate": res.raw_prob_legitimate,
            "raw_prob_phishing": res.raw_prob_phishing,
            "calibrated_prob_phishing": res.calibrated_prob_phishing,
            "risk_score_0_100": res.risk_score_0_100,
            "risk_tier": res.risk_tier,
            "conformal_alpha": res.conformal_alpha,
            "conformal_mondrian": res.conformal_mondrian,
            "conformal_set": list(res.conformal_set),
            "conformal_set_label": res.conformal_set_label,
            "conformal_status": res.conformal_status,
            "anomaly_score": res.anomaly_score,
            "is_structural_anomaly": res.is_structural_anomaly,
            "distribution_shift_advisory": has_path_or_query,
            "brandshield": _serialize_brandshield(res.brandshield),
            "forensics": _serialize_forensics(res.validation.normalized_url),
            "features": res.features_df.iloc[0].to_dict(),
            "shap": {
                "explainer_type": res.shap_explanation.get("explainer_type", ""),
                "base_value_phishing": res.shap_explanation.get("base_value_phishing", 0.0),
                "contributions": res.shap_explanation.get("contributions", []),
            },
        }
    )


async def api_scan_hybrid(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)

    raw_url = str(body.get("url", ""))
    model_key = str(body.get("model_key", "xgboost"))
    try:
        alpha = float(body.get("alpha", 0.05))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Invalid significance level alpha."}, status_code=400)
    mondrian = bool(body.get("mondrian", False))
    compute_shap = bool(body.get("compute_shap", True))

    if model_key not in MODEL_DISPLAY_NAMES:
        return JSONResponse({"error": f"Unknown model_key '{model_key}'."}, status_code=400)
    if not 0.005 <= alpha <= 0.50:
        return JSONResponse({"error": "alpha must be between 0.005 and 0.50."}, status_code=400)

    try:
        res = scan_url_hybrid(
            raw_url=raw_url,
            model_key=model_key,
            alpha=alpha,
            mondrian=mondrian,
            compute_shap=compute_shap,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    fetch = res.extraction.fetch_result
    return JSONResponse(
        {
            "mode": "hybrid",
            "hybrid_available": res.hybrid_available,
            "unavailable_reason": res.unavailable_reason,
            "url": res.validation.normalized_url,
            "hostname": res.validation.hostname,
            "fetch_status": {
                "success": fetch.success,
                "http_status": fetch.http_status,
                "redirect_count": fetch.redirect_count,
                "content_type": fetch.content_type,
                "bytes_read": fetch.bytes_read,
                "blocked_by_security": fetch.blocked_by_security,
                "error_reason": fetch.error_reason,
            },
            "model_key": res.model_key,
            "model_display_name": res.model_display_name,
            "predicted_label": res.predicted_label,
            "predicted_class_name": res.predicted_class_name,
            "raw_prob_legitimate": res.raw_prob_legitimate,
            "raw_prob_phishing": res.raw_prob_phishing,
            "calibrated_prob_phishing": res.calibrated_prob_phishing,
            "risk_score_0_100": res.risk_score_0_100,
            "risk_tier": res.risk_tier,
            "conformal_set_label": res.conformal_set_label,
            "conformal_status": res.conformal_status,
            "anomaly_score": res.anomaly_score,
            "is_structural_anomaly": res.is_structural_anomaly,
            "distribution_shift_status": res.distribution_shift_status,
            "brandshield": _serialize_brandshield(res.brandshield),
            "forensics": _serialize_forensics(res.validation.normalized_url),
            "url_features": res.extraction.url_features,
            "webpage_features": res.extraction.webpage_features,
            "unavailable_features": res.extraction.unavailable_features,
            "shap": res.shap_explanation,
        }
    )


async def api_laboratory(request: Request) -> JSONResponse:
    pipeline = request.query_params.get("pipeline", "url_only")
    if pipeline not in ("url_only", "full_feature"):
        return JSONResponse({"error": "pipeline must be 'url_only' or 'full_feature'"}, status_code=400)

    metrics = _read_json(f"metrics_{pipeline}.json")
    roc_curves: dict[str, dict[str, list[float]]] = {}
    npz_path = METRICS_DIR / "test_probs_url_only.npz"
    if pipeline == "url_only" and npz_path.exists():
        data = np.load(npz_path)
        y_test = data["y_test"]
        for mk in MODEL_DISPLAY_NAMES:
            if mk in data.files:
                fpr, tpr, _ = roc_curve(y_test, data[mk])
                # Downsample curve smoothly to <= 60 points for clean UI charting
                step = max(1, len(fpr) // 60)
                idx = np.unique(np.append(np.arange(0, len(fpr), step), len(fpr) - 1))
                roc_curves[mk] = {
                    "fpr": [round(float(v), 5) for v in fpr[idx]],
                    "tpr": [round(float(v), 5) for v in tpr[idx]],
                }
    return JSONResponse({"pipeline": pipeline, "metrics": metrics, "roc_curves": roc_curves})


async def api_xai(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "evaluation": _read_json("shap_evaluation.json"),
            "global_importance": _read_csv_records("shap_global_importance.csv"),
        }
    )


async def api_conformal(request: Request) -> JSONResponse:
    model_key = request.query_params.get("model", "xgboost")
    try:
        alpha = float(request.query_params.get("alpha", "0.05"))
    except ValueError:
        return JSONResponse({"error": "Invalid alpha parameter"}, status_code=400)
    mondrian = request.query_params.get("mondrian", "false").lower() == "true"

    if not 0.005 <= alpha <= 0.50:
        return JSONResponse({"error": "alpha must be in [0.005, 0.50]"}, status_code=400)

    cals_path = ADVANCED_MODELS_DIR / "conformal_calibrators_all.joblib"
    npz_path = METRICS_DIR / "test_probs_url_only.npz"
    live_eval = {}
    if cals_path.exists() and npz_path.exists():
        cals = joblib.load(cals_path)
        data = np.load(npz_path)
        if model_key in cals and model_key in data.files:
            df_live = evaluate_conformal_grid(
                cals[model_key], data[model_key], data["y_test"], alphas=[alpha], mondrian=mondrian
            )
            live_eval = df_live.iloc[0].to_dict()

    return JSONResponse(
        {
            "live": live_eval,
            "calibration_summary": _read_json("calibration_evaluation.json"),
            "grid": _read_csv_records("conformal_evaluation.csv"),
        }
    )


async def api_dataset(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "audit": _read_json("dataset_audit.json"),
            "leakage": _read_json("leakage_audit.json"),
            "eda": _read_json("eda_summary.json"),
            "extractor_audit": _read_csv_records("url_extractor_audit.csv"),
            "feature_catalog": _read_csv_records("feature_catalog.csv"),
        }
    )


async def api_anomaly(request: Request) -> JSONResponse:
    return JSONResponse(_read_json("anomaly_evaluation.json"))


async def api_health(request: Request) -> JSONResponse:
    url_models = [k for k in MODEL_DISPLAY_NAMES if (URL_MODELS_DIR / f"{k}.joblib").exists()]
    hybrid_models = [k for k in MODEL_DISPLAY_NAMES if (HYBRID_MODELS_DIR / f"{k}.joblib").exists()]
    registry = load_brand_registry()
    return JSONResponse(
        {
            "status": "ok",
            "service": "phishguard-ai",
            "url_only_models": url_models,
            "hybrid_models": hybrid_models,
            "monitored_brands_count": len(registry.brands),
            "conformal_ready": (ADVANCED_MODELS_DIR / "conformal_calibrators_all.joblib").exists(),
            "isolation_forest_ready": (ADVANCED_MODELS_DIR / "isolation_forest.joblib").exists(),
        }
    )


async def api_brands(request: Request) -> JSONResponse:
    registry = load_brand_registry()
    brands = [
        {
            "brand": entry.canonical_name,
            "brand_tokens": list(entry.brand_tokens),
            "official_domains": sorted(entry.official_domains),
        }
        for entry in sorted(registry.brands, key=lambda b: b.canonical_name.lower())
    ]
    return JSONResponse(
        {
            "count": len(brands),
            "suspicious_keywords_count": len(registry.suspicious_keywords),
            "brands": brands,
        }
    )


async def api_scan_batch(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)

    raw_input = body.get("urls", [])
    if isinstance(raw_input, str):
        raw_urls = [line.strip() for line in raw_input.splitlines() if line.strip()]
    elif isinstance(raw_input, list):
        raw_urls = [str(x).strip() for x in raw_input if str(x).strip()]
    else:
        return JSONResponse({"error": "'urls' must be a list of URLs or newline-delimited string."}, status_code=400)

    if not raw_urls:
        return JSONResponse({"error": "Provide at least one non-empty URL."}, status_code=400)

    model_key = str(body.get("model_key", "xgboost"))
    if model_key not in MODEL_DISPLAY_NAMES:
        return JSONResponse({"error": f"Unknown model_key '{model_key}'."}, status_code=400)
    try:
        alpha = float(body.get("alpha", 0.05))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Invalid significance level alpha."}, status_code=400)
    if not 0.005 <= alpha <= 0.50:
        return JSONResponse({"error": "alpha must be between 0.005 and 0.50."}, status_code=400)
    mondrian = bool(body.get("mondrian", False))

    try:
        rep = scan_urls_batch(
            raw_urls=raw_urls,
            model_key=model_key,
            alpha=alpha,
            mondrian=mondrian,
            max_urls=50,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    clean_df = rep.results_df.astype(object).where(pd.notna(rep.results_df), None)
    return JSONResponse(
        {
            "total_submitted": rep.total_submitted,
            "valid_count": rep.valid_count,
            "invalid_count": rep.invalid_count,
            "predicted_phishing_count": rep.predicted_phishing_count,
            "predicted_legitimate_count": rep.predicted_legitimate_count,
            "brandshield_flagged_count": rep.brandshield_flagged_count,
            "anomaly_outlier_count": rep.anomaly_outlier_count,
            "results": clean_df.to_dict(orient="records"),
        }
    )


app = Starlette(
    debug=False,
    routes=[
        Route("/", index_page, methods=["GET"]),
        Route("/figures/{filename:str}", serve_figure, methods=["GET"]),
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/brands", api_brands, methods=["GET"]),
        Route("/api/overview", api_overview, methods=["GET"]),
        Route("/api/scan", api_scan, methods=["POST"]),
        Route("/api/scan_hybrid", api_scan_hybrid, methods=["POST"]),
        Route("/api/scan_batch", api_scan_batch, methods=["POST"]),
        Route("/api/laboratory", api_laboratory, methods=["GET"]),
        Route("/api/xai", api_xai, methods=["GET"]),
        Route("/api/conformal", api_conformal, methods=["GET"]),
        Route("/api/dataset", api_dataset, methods=["GET"]),
        Route("/api/anomaly", api_anomaly, methods=["GET"]),
    ],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("phishguard.api:app", host="127.0.0.1", port=8000, reload=False)
