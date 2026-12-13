"""Unit & integration tests for BrandShield lookalike and brand impersonation detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phishguard.brandshield import (
    BrandEntry,
    BrandRegistry,
    analyze_brand_impersonation,
    extract_registrable_domain,
    levenshtein_distance,
    levenshtein_similarity,
    normalize_leetspeak,
)
from phishguard.config import URL_MODELS_DIR


def test_psl_aware_registrable_domain_extraction() -> None:
    assert extract_registrable_domain("www.paypal.com") == ("paypal.com", "paypal", "www")
    assert extract_registrable_domain("accounts.google.com") == ("google.com", "google", "accounts")
    assert extract_registrable_domain("login.paypal.co.uk") == ("paypal.co.uk", "paypal", "login")
    assert extract_registrable_domain("paypal-login.attacker.com") == ("attacker.com", "attacker", "paypal-login")
    assert extract_registrable_domain("paypal-login.firebaseapp.com") == ("paypal-login.firebaseapp.com", "paypal-login", "")


def test_legitimate_brand_domain_and_subdomain_no_false_positive() -> None:
    for url, expected_brand in (
        ("https://www.paypal.com", "PayPal"),
        ("https://developer.paypal.com/docs/api/payments", "PayPal"),
        ("https://accounts.google.com/signin", "Google"),
        ("https://github.com/login", "GitHub"),
    ):
        res = analyze_brand_impersonation(url)
        assert res.is_valid_host
        assert res.is_official_domain
        assert res.detected_brand == expected_brand
        assert res.risk_level == "Low"
        assert res.detected_techniques == ()


def test_typosquatting_lookalike_domain_detected() -> None:
    res = analyze_brand_impersonation("https://www.paypall.com/account")
    assert not res.is_official_domain
    assert res.detected_brand == "PayPal"
    assert res.risk_level == "High"
    assert res.similarity_score is not None and res.similarity_score >= 0.75
    assert "Typosquatting (Levenshtein Similarity)" in res.detected_techniques


def test_attacker_subdomain_impersonation_detected() -> None:
    res = analyze_brand_impersonation("https://paypal-login.attacker-domain.com/verify")
    assert not res.is_official_domain
    assert res.detected_brand == "PayPal"
    assert res.registrable_domain == "attacker-domain.com"
    assert res.risk_level == "High"
    assert "Subdomain Brand Impersonation" in res.detected_techniques
    assert "Brand + Authentication Keyword Combination" in res.detected_techniques


def test_character_substitution_leetspeak_detected() -> None:
    for url, brand in (
        ("https://www.paypa1.com/login", "PayPal"),
        ("https://g00gle-security.net/auth", "Google"),
        ("https://rnicrosoft-support.org/confirm", "Microsoft"),
    ):
        res = analyze_brand_impersonation(url)
        assert not res.is_official_domain
        assert res.detected_brand == brand
        assert res.risk_level == "High"
        assert "Character Substitution (Leetspeak)" in res.detected_techniques


def test_unicode_homoglyph_attack_detected() -> None:
    # Cyrillic 'а' (\u0430) inside pаypal.com
    homoglyph_url = "https://www.p\u0430ypal.com/signin"
    res = analyze_brand_impersonation(homoglyph_url)
    assert not res.is_official_domain
    assert res.detected_brand == "PayPal"
    assert res.risk_level == "High"
    assert "Homoglyph / Unicode Confusable" in res.detected_techniques


def test_punycode_idn_attack_detected() -> None:
    # xn--pypal-4ve encodes 'pаypal' (with Cyrillic 'а')
    res = analyze_brand_impersonation("https://xn--pypal-4ve.com/login")
    assert not res.is_official_domain
    assert res.detected_brand == "PayPal"
    assert res.risk_level == "High"
    assert "Punycode / IDN Domain" in res.detected_techniques
    assert "Homoglyph / Unicode Confusable" in res.detected_techniques


def test_brand_in_url_path_handled_cautiously() -> None:
    # Incidental brand mention in a non-auth blog path must stay Low risk
    benign_article = analyze_brand_impersonation("https://technews.example.org/articles/paypal-earnings")
    assert not benign_article.is_official_domain
    assert benign_article.detected_brand == "PayPal"
    assert benign_article.risk_level == "Low"
    assert "Brand Keyword in URL Path (Third-Party Host)" in benign_article.detected_techniques

    # Path brand mention + auth keyword -> Medium (still warns path mention alone isn't proof)
    auth_path = analyze_brand_impersonation("https://random-host.org/paypal/login")
    assert auth_path.detected_brand == "PayPal"
    assert auth_path.risk_level == "Medium"
    assert "not proof of phishing" in " ".join(auth_path.evidence).lower()


def test_unknown_brand_and_non_guarantee_disclaimer() -> None:
    res = analyze_brand_impersonation("https://www.southbankmosaics.com")
    assert res.is_valid_host
    assert res.detected_brand is None
    assert not res.is_official_domain
    assert res.risk_level == "Low"
    assert "NOT proof that the URL is safe" in res.disclaimer


@pytest.mark.parametrize(
    "bad_input",
    ["", "   ", "javascript:alert(1)", "http://[invalid-ipv6", "data:text/html,hi"],
)
def test_invalid_and_malformed_urls_do_not_crash(bad_input: str) -> None:
    res = analyze_brand_impersonation(bad_input)
    assert not res.is_valid_host
    assert res.risk_level == "Low"


def test_configurable_custom_brand_registry() -> None:
    custom_reg = BrandRegistry(
        brands=(
            BrandEntry(
                canonical_name="AcmeBank",
                brand_tokens=("acmebank",),
                official_domains=("acmebank.com",),
            ),
        ),
        suspicious_keywords=("login", "verify"),
    )
    res = analyze_brand_impersonation("https://acmebank-verify.evil.net", registry=custom_reg)
    assert res.detected_brand == "AcmeBank"
    assert res.risk_level == "High"


def test_levenshtein_and_leetspeak_helpers() -> None:
    assert levenshtein_distance("paypal", "paypall") == 1
    assert levenshtein_similarity("paypal", "paypal") == 1.0
    norm, notes = normalize_leetspeak("paypa1")
    assert norm == "paypal"
    assert len(notes) >= 1


def test_ml_predictions_untouched_by_brandshield() -> None:
    if not (URL_MODELS_DIR / "xgboost.joblib").exists():
        pytest.skip("URL-only models not yet trained.")

    from phishguard.features import extract_url_dataframe
    from phishguard.inference import scan_url
    from phishguard.modeling import load_saved_url_pipeline, predict_url_features

    u = "https://paypa1-secure.attacker-domain.com/login"
    scan_res = scan_url(u, model_key="xgboost", alpha=0.05, compute_shap=False)
    pipe, _ = load_saved_url_pipeline("xgboost")
    raw_p = float(predict_url_features(pipe, extract_url_dataframe([u]))[0])

    assert scan_res.raw_prob_legitimate == pytest.approx(raw_p, abs=1e-12)
    assert scan_res.brandshield is not None
    assert scan_res.brandshield.detected_brand == "PayPal"
    assert scan_res.brandshield.risk_level == "High"
