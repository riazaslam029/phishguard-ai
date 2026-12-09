"""Feature definitions, URL validation, deterministic URL feature extraction, and leakage catalog."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from phishguard.config import TARGET_COL

# ---------------------------------------------------------------------------
# Exact ordered feature sets for the Two-Pipeline Architecture
# ---------------------------------------------------------------------------

# Pipeline A: 19 purely deterministic URL-only features computable from a raw URL string
# without visiting the webpage or relying on private/external reference corpora.
URL_ONLY_FEATURES: list[str] = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "CharContinuationRate",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

# Identifiers and raw high-cardinality text columns excluded from numeric modeling
IDENTIFIER_AND_TEXT_COLS: list[str] = [
    "FILENAME",
    "URL",
    "Domain",
    "TLD",
    "Title",
]

# Features excluded due to dataset-construction target leakage
# URLSimilarityIndex == 100.0 for 100% of legitimate sites (min=100.0, max=100.0, corr=0.8604)
LEAKAGE_FEATURES: list[str] = [
    "URLSimilarityIndex",
]

# Corpus-derived URL statistical features (not deterministically computable from an isolated URL
# without the author's external TLD/character probability tables; allowed in offline Pipeline B
# with explicit documentation, excluded from live Pipeline A).
CORPUS_STATISTICAL_URL_FEATURES: list[str] = [
    "TLDLegitimateProb",
    "URLCharProb",
]

# Webpage / HTML / DOM-derived features (require fetching or inspecting page content;
# strictly excluded from Pipeline A live URL scanner, included in Pipeline B offline benchmark).
WEBPAGE_DERIVED_FEATURES: list[str] = [
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
]

# Pipeline B: 49 eligible numeric features for Offline Full-Feature Research Benchmark
FULL_RESEARCH_FEATURES: list[str] = (
    URL_ONLY_FEATURES + CORPUS_STATISTICAL_URL_FEATURES + WEBPAGE_DERIVED_FEATURES
)

# Pipeline C: 46 live-extractable Hybrid features (19 URL-only + 27 static HTML/redirect features).
# Excludes corpus-statistical tables (TLDLegitimateProb, URLCharProb), construction leakage
# (URLSimilarityIndex), and Robots (which requires a separate /robots.txt request).
HYBRID_WEBPAGE_FEATURES: list[str] = [
    c for c in WEBPAGE_DERIVED_FEATURES if c != "Robots"
]
HYBRID_FEATURES: list[str] = URL_ONLY_FEATURES + HYBRID_WEBPAGE_FEATURES
HYBRID_UNAVAILABLE_FROM_HTML: dict[str, str] = {
    "TLDLegitimateProb": "Requires author's proprietary Top-10M legitimate TLD probability corpus (excluded from live Hybrid model).",
    "URLCharProb": "Requires author's proprietary legitimate character probability table (excluded from live Hybrid model).",
    "Robots": "Requires separate /robots.txt network request; intentionally skipped to minimize outbound requests (excluded from live Hybrid model).",
    "URLSimilarityIndex": "Excluded across all pipelines due to dataset-construction target leakage (100.0 for all legitimate rows).",
}

FEATURE_DTYPES: dict[str, str] = {
    "URLLength": "int64",
    "DomainLength": "int64",
    "IsDomainIP": "int64",
    "TLDLength": "int64",
    "NoOfSubDomain": "int64",
    "CharContinuationRate": "float64",
    "HasObfuscation": "int64",
    "NoOfObfuscatedChar": "int64",
    "ObfuscationRatio": "float64",
    "NoOfLettersInURL": "int64",
    "LetterRatioInURL": "float64",
    "NoOfDegitsInURL": "int64",
    "DegitRatioInURL": "float64",
    "NoOfEqualsInURL": "int64",
    "NoOfQMarkInURL": "int64",
    "NoOfAmpersandInURL": "int64",
    "NoOfOtherSpecialCharsInURL": "int64",
    "SpacialCharRatioInURL": "float64",
    "IsHTTPS": "int64",
}

FEATURE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "FILENAME": ("Identifier", "Unique record file ID; dropped to prevent ID memorization."),
    "URL": ("Raw String", "Full URL string; parsed deterministically into lexical features."),
    "URLLength": ("URL-Only", "Total character length of the normalized URL string."),
    "Domain": ("Raw String", "Hostname extracted from URL; high-cardinality string excluded from numeric models."),
    "DomainLength": ("URL-Only", "Character length of the domain/hostname."),
    "IsDomainIP": ("URL-Only", "Binary indicator (1/0) whether hostname is a raw IPv4/IPv6 address."),
    "TLD": ("Raw String", "Top-level domain string; high-cardinality categorical excluded from models."),
    "URLSimilarityIndex": ("Leakage-Excluded", "Corpus similarity index (100.0 for 100% of legitimate rows); excluded due to construction leakage."),
    "CharContinuationRate": ("URL-Only", "Sum of longest consecutive alpha/digit/special runs divided by SLD length."),
    "TLDLegitimateProb": ("Corpus-URL (Pipeline B)", "Empirical legitimacy probability of TLD from reference corpus; Pipeline B only."),
    "URLCharProb": ("Corpus-URL (Pipeline B)", "Character distribution probability from reference corpus; Pipeline B only."),
    "TLDLength": ("URL-Only", "Character length of the top-level domain (0 for IP hosts)."),
    "NoOfSubDomain": ("URL-Only", "Number of subdomains beyond registered domain + TLD."),
    "HasObfuscation": ("URL-Only", "Binary indicator (1/0) of percent-encoding or @ credential obfuscation."),
    "NoOfObfuscatedChar": ("URL-Only", "Count of obfuscated characters (percent-encoded triplets / @ patterns)."),
    "ObfuscationRatio": ("URL-Only", "Ratio of NoOfObfuscatedChar to URLLength."),
    "NoOfLettersInURL": ("URL-Only", "Count of alphabetic characters in the URL body (excluding scheme & www.)."),
    "LetterRatioInURL": ("URL-Only", "Ratio of NoOfLettersInURL to URLLength."),
    "NoOfDegitsInURL": ("URL-Only", "Count of numeric digits in the URL body."),
    "DegitRatioInURL": ("URL-Only", "Ratio of NoOfDegitsInURL to URLLength."),
    "NoOfEqualsInURL": ("URL-Only", "Count of '=' query assignment characters in the URL."),
    "NoOfQMarkInURL": ("URL-Only", "Count of '?' query delimiter characters in the URL."),
    "NoOfAmpersandInURL": ("URL-Only", "Count of '&' query separator characters in the URL."),
    "NoOfOtherSpecialCharsInURL": ("URL-Only", "Count of other non-alphanumeric special characters in URL body."),
    "SpacialCharRatioInURL": ("URL-Only", "Ratio of NoOfOtherSpecialCharsInURL to URLLength."),
    "IsHTTPS": ("URL-Only", "Binary indicator (1/0) whether URL scheme is strictly 'https'."),
    "LineOfCode": ("Webpage (Pipeline B)", "Total lines of HTML source code."),
    "LargestLineLength": ("Webpage (Pipeline B)", "Maximum line length in webpage HTML source."),
    "HasTitle": ("Webpage (Pipeline B)", "Whether HTML document includes a <title> tag."),
    "Title": ("Raw String", "Raw HTML <title> text; webpage-derived high-cardinality text excluded."),
    "DomainTitleMatchScore": ("Webpage (Pipeline B)", "Token overlap score between domain and page title."),
    "URLTitleMatchScore": ("Webpage (Pipeline B)", "Token overlap score between URL and page title."),
    "HasFavicon": ("Webpage (Pipeline B)", "Whether page references a favicon."),
    "Robots": ("Webpage (Pipeline B)", "Presence of robots directives / robots.txt metadata."),
    "IsResponsive": ("Webpage (Pipeline B)", "Whether page includes responsive viewport/CSS signals."),
    "NoOfURLRedirect": ("Webpage (Pipeline B)", "Number of HTTP/meta redirects observed when fetching."),
    "NoOfSelfRedirect": ("Webpage (Pipeline B)", "Number of redirects pointing back to same domain."),
    "HasDescription": ("Webpage (Pipeline B)", "Whether HTML includes a meta description tag."),
    "NoOfPopup": ("Webpage (Pipeline B)", "Count of popup/window-open constructs in page scripts."),
    "NoOfiFrame": ("Webpage (Pipeline B)", "Count of <iframe> elements in HTML."),
    "HasExternalFormSubmit": ("Webpage (Pipeline B)", "Whether form action targets an external domain."),
    "HasSocialNet": ("Webpage (Pipeline B)", "Presence of social network profile links."),
    "HasSubmitButton": ("Webpage (Pipeline B)", "Presence of form submit button."),
    "HasHiddenFields": ("Webpage (Pipeline B)", "Presence of hidden HTML input fields."),
    "HasPasswordField": ("Webpage (Pipeline B)", "Presence of password input field."),
    "Bank": ("Webpage (Pipeline B)", "Presence of banking-related keywords in webpage text."),
    "Pay": ("Webpage (Pipeline B)", "Presence of payment-related keywords in webpage text."),
    "Crypto": ("Webpage (Pipeline B)", "Presence of cryptocurrency keywords in webpage text."),
    "HasCopyrightInfo": ("Webpage (Pipeline B)", "Presence of copyright notice in webpage footer/content."),
    "NoOfImage": ("Webpage (Pipeline B)", "Count of <img> elements."),
    "NoOfCSS": ("Webpage (Pipeline B)", "Count of linked/embedded CSS resources."),
    "NoOfJS": ("Webpage (Pipeline B)", "Count of linked/embedded JavaScript resources."),
    "NoOfSelfRef": ("Webpage (Pipeline B)", "Count of hyperlinks pointing to same domain."),
    "NoOfEmptyRef": ("Webpage (Pipeline B)", "Count of empty or '#' placeholder hyperlinks."),
    "NoOfExternalRef": ("Webpage (Pipeline B)", "Count of hyperlinks pointing to external domains."),
    TARGET_COL: ("Target", "Binary ground-truth label: 1 = Legitimate, 0 = Phishing."),
}


@dataclass(frozen=True)
class URLValidationResult:
    """Result of safe, offline URL syntax validation."""

    is_valid: bool
    normalized_url: str
    error_message: str = ""
    hostname: str = ""
    scheme: str = ""


_DANGEROUS_SCHEMES = ("javascript", "data", "vbscript", "file", "about", "blob")
_HOST_LABEL_RE = re.compile(r"^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$")


def validate_url(raw_url: str) -> URLValidationResult:
    """Validate and normalize a user-supplied URL safely without any network I/O.

    Never visits, resolves, or executes the URL. Rejects empty inputs, whitespace,
    unsafe script/data schemes, missing hostnames, and malformed hosts.
    """
    if not isinstance(raw_url, str):
        return URLValidationResult(False, "", "URL must be a text string.")

    cleaned = raw_url.strip()
    if not cleaned:
        return URLValidationResult(False, "", "Please enter a URL to scan.")

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return URLValidationResult(
            False, "", "Invalid URL: URLs must not contain control characters."
        )

    if any(ch.isspace() for ch in cleaned):
        return URLValidationResult(
            False, "", "Invalid URL: URLs must not contain spaces or whitespace characters."
        )

    if len(cleaned) > 2048:
        return URLValidationResult(
            False, "", "Invalid URL: input exceeds maximum supported length (2048 characters)."
        )

    lowered = cleaned.lower()
    for scheme in _DANGEROUS_SCHEMES:
        if lowered.startswith(f"{scheme}:"):
            return URLValidationResult(
                False,
                "",
                f"Unsafe or unsupported scheme '{scheme}:'. Only http:// and https:// URLs are supported.",
            )

    if "://" not in cleaned:
        return URLValidationResult(
            False,
            "",
            "Missing URL scheme. Please include 'http://' or 'https://' (e.g., https://example.com).",
        )

    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        return URLValidationResult(False, "", f"Malformed URL syntax: {exc}")

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return URLValidationResult(
            False,
            "",
            f"Unsupported URL scheme '{scheme}'. Only 'http' and 'https' are supported.",
        )

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return URLValidationResult(False, "", "Invalid URL: missing domain or IP hostname.")

    # Validate IPv4/IPv6 or standard DNS hostname
    is_valid_ip = False
    try:
        ipaddress.ip_address(hostname)
        is_valid_ip = True
    except ValueError:
        is_valid_ip = False

    if not is_valid_ip:
        safe_host = re.sub(r"[^a-zA-Z0-9.:_-]", "?", hostname)[:80]
        if "." not in hostname or hostname.startswith(".") or hostname.endswith("."):
            return URLValidationResult(
                False,
                "",
                f"Invalid hostname '{safe_host}': expected a domain with a TLD (e.g., example.com) or valid IP.",
            )
        labels = hostname.split(".")
        if any(not _HOST_LABEL_RE.match(lbl) for lbl in labels):
            return URLValidationResult(
                False,
                "",
                f"Invalid hostname '{safe_host}': contains illegal domain label characters.",
            )
        if not re.match(r"^[a-zA-Z]{2,63}$|^xn--[a-zA-Z0-9-]+$", labels[-1]):
            return URLValidationResult(
                False,
                "",
                f"Invalid top-level domain in hostname '{safe_host}'.",
            )

    # Validate optional explicit port
    try:
        _ = parsed.port
    except ValueError:
        return URLValidationResult(False, "", "Invalid URL: port number must be between 0 and 65535.")

    return URLValidationResult(
        is_valid=True,
        normalized_url=cleaned,
        error_message="",
        hostname=hostname,
        scheme=scheme,
    )


def _is_ip_address(hostname: str) -> bool:
    if not hostname:
        return False
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _longest_run(pattern: str, text: str) -> int:
    return max((len(m.group(0)) for m in re.finditer(pattern, text)), default=0)


def extract_url_features(url: str) -> dict[str, int | float]:
    """Deterministically extract the 19 URL-only features from a raw URL string.

    Guarantees exact feature names, order, and types matching `URL_ONLY_FEATURES`.
    Never performs network calls, DNS lookups, or page fetching.
    """
    u = str(url).strip()
    try:
        parsed = urlparse(u)
        hostname = (parsed.hostname or "").strip().lower()
        scheme = parsed.scheme.lower()
    except ValueError:
        # Defensive fallback for malformed dataset URLs (e.g., invalid bracketed IPv6)
        m = re.match(r"^(https?)://([^/?#]+)", u, flags=re.IGNORECASE)
        scheme = m.group(1).lower() if m else ""
        netloc = m.group(2).lower() if m else ""
        hostname = netloc.split("@")[-1].split(":")[0]

    url_len = len(u)
    domain_len = len(hostname)
    is_ip = int(_is_ip_address(hostname))

    parts = [p for p in hostname.split(".") if p]
    if is_ip:
        tld = ""
        n_sub = max(0, len(parts) - 2)
    else:
        tld = parts[-1] if len(parts) >= 2 else ""
        n_sub = max(0, len(parts) - 2)
    tld_len = len(tld)

    # CharContinuationRate computed on second-level+subdomains excluding leading www. and TLD
    sld = hostname[4:] if hostname.startswith("www.") else hostname
    sld_core = sld.rsplit(".", 1)[0] if ("." in sld and not is_ip) else sld
    if sld_core:
        ra = _longest_run(r"[a-zA-Z]+", sld_core)
        rd = _longest_run(r"[0-9]+", sld_core)
        rs = _longest_run(r"[^a-zA-Z0-9]+", sld_core)
        char_cont = float((ra + rd + rs) / len(sld_core))
    else:
        char_cont = 0.0

    # Obfuscation: percent-encoded sequences (%XX) + credential '@' in authority
    obf_pct = len(re.findall(r"%[0-9a-fA-F]{2}", u)) * 3
    at_obf = 1 if ("@" in (parsed.netloc if "parsed" in locals() else "")) else 0
    n_obf = int(obf_pct + at_obf)
    has_obf = int(n_obf > 0)
    obf_ratio = float(n_obf / url_len) if url_len > 0 else 0.0

    # Body after scheme and optional www. (matches PhiUSIIL convention)
    body = re.sub(r"^https?://(?:www\.)?", "", u, flags=re.IGNORECASE)
    n_letters = sum(1 for ch in body if ch.isascii() and ch.isalpha())
    n_digits = sum(1 for ch in body if ch.isascii() and ch.isdigit())
    n_eq = u.count("=")
    n_q = u.count("?")
    n_amp = u.count("&")
    n_other = sum(
        1 for ch in body if not (ch.isascii() and ch.isalnum()) and ch not in "=?&%"
    )

    letter_ratio = float(n_letters / url_len) if url_len > 0 else 0.0
    digit_ratio = float(n_digits / url_len) if url_len > 0 else 0.0
    special_ratio = float(n_other / url_len) if url_len > 0 else 0.0
    is_https = int(scheme == "https")

    return {
        "URLLength": int(url_len),
        "DomainLength": int(domain_len),
        "IsDomainIP": int(is_ip),
        "TLDLength": int(tld_len),
        "NoOfSubDomain": int(n_sub),
        "CharContinuationRate": round(char_cont, 6),
        "HasObfuscation": int(has_obf),
        "NoOfObfuscatedChar": int(n_obf),
        "ObfuscationRatio": round(obf_ratio, 6),
        "NoOfLettersInURL": int(n_letters),
        "LetterRatioInURL": round(letter_ratio, 6),
        "NoOfDegitsInURL": int(n_digits),
        "DegitRatioInURL": round(digit_ratio, 6),
        "NoOfEqualsInURL": int(n_eq),
        "NoOfQMarkInURL": int(n_q),
        "NoOfAmpersandInURL": int(n_amp),
        "NoOfOtherSpecialCharsInURL": int(n_other),
        "SpacialCharRatioInURL": round(special_ratio, 6),
        "IsHTTPS": int(is_https),
    }


def extract_url_dataframe(urls: Iterable[str]) -> pd.DataFrame:
    """Extract the deterministic URL-only feature matrix with enforced schema & column order."""
    records = [extract_url_features(u) for u in urls]
    df_out = pd.DataFrame(records, columns=URL_ONLY_FEATURES)
    for col, dtype in FEATURE_DTYPES.items():
        df_out[col] = df_out[col].astype(dtype)
    return df_out


def validate_feature_schema(df: pd.DataFrame, expected_cols: list[str]) -> None:
    """Verify exact column presence, order, and absence of NaNs/infs."""
    actual_cols = list(df.columns)
    if actual_cols != expected_cols:
        raise ValueError(
            f"Feature schema mismatch.\nExpected ({len(expected_cols)}): {expected_cols}\n"
            f"Actual ({len(actual_cols)}): {actual_cols}"
        )
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"NaN values detected in feature columns: {bad}")
    arr = df.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite (inf/-inf) values detected in feature matrix.")


def audit_url_extractor_against_csv(df: pd.DataFrame, sample_size: int = 10_000) -> pd.DataFrame:
    """Compare deterministic URL-only extraction from raw URLs against CSV precomputed columns.

    Documents empirical correlation, MAE, and extraction quirks found in the raw CSV
    (e.g., URLLength -1 offset correlated with source feed, IsHTTPS substring matching,
    NoOfAmpersandInURL counting '%' in the original dataset).
    """
    sample = df.sample(min(sample_size, len(df)), random_state=42)
    extracted = extract_url_dataframe(sample["URL"])
    rows = []
    for col in URL_ONLY_FEATURES:
        a = extracted[col].to_numpy(dtype=np.float64)
        b = sample[col].to_numpy(dtype=np.float64)
        corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
        mae = float(np.mean(np.abs(a - b)))
        exact_rate = float(np.mean(np.isclose(a, b, atol=1e-3)))
        rows.append(
            {
                "feature": col,
                "pearson_r": round(corr, 5),
                "mae": round(mae, 5),
                "exact_match_rate": round(exact_rate, 4),
            }
        )
    return pd.DataFrame(rows)


def build_feature_catalog_dataframe() -> pd.DataFrame:
    """Return a structured DataFrame documenting all 56 dataset columns and inclusion decisions."""
    url_set = set(URL_ONLY_FEATURES)
    full_set = set(FULL_RESEARCH_FEATURES)
    rows = []
    for col, (category, desc) in FEATURE_DESCRIPTIONS.items():
        rows.append(
            {
                "feature": col,
                "category": category,
                "in_url_only_pipeline": col in url_set,
                "in_full_research_pipeline": col in full_set,
                "description": desc,
            }
        )
    return pd.DataFrame(rows)
