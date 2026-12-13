"""Auxiliary URL structural & Shannon-entropy forensics (non-ML security telemetry)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

URL_SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rb.gy",
        "cutt.ly",
        "tiny.cc",
        "rebrand.ly",
        "shorturl.at",
        "lnkd.in",
        "s.id",
    }
)

SENSITIVE_FILE_EXTENSIONS: tuple[str, ...] = (
    ".exe",
    ".msi",
    ".bat",
    ".cmd",
    ".ps1",
    ".scr",
    ".vbs",
    ".apk",
    ".dmg",
    ".iso",
)


@dataclass(frozen=True)
class URLForensicsReport:
    """Offline lexical/structural forensics complementing ML and BrandShield outputs."""

    hostname_entropy: float
    path_query_entropy: float
    path_depth: int
    query_param_count: int
    explicit_port: int | None
    has_non_standard_port: bool
    is_url_shortener: bool
    has_userinfo_at: bool
    suspicious_file_extension: str | None
    findings: tuple[str, ...]


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    ent = -sum((cnt / n) * math.log2(cnt / n) for cnt in counts.values())
    return round(ent, 4)


def analyze_url_forensics(normalized_url: str) -> URLForensicsReport:
    """Compute deterministic lexical & structural forensics for a normalized URL."""
    parsed = urlparse(normalized_url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""

    host_ent = shannon_entropy(host)
    pq_ent = shannon_entropy(f"{path}?{query}" if query else path)
    depth = len([seg for seg in path.split("/") if seg])
    q_count = len(parse_qs(query, keep_blank_values=True)) if query else 0

    try:
        port = parsed.port
    except ValueError:
        port = None
    non_std_port = port is not None and port not in (80, 443)
    is_shortener = host in URL_SHORTENER_DOMAINS or any(
        host.endswith(f".{s}") for s in URL_SHORTENER_DOMAINS
    )
    has_at = "@" in (parsed.netloc or "")

    low_path = path.lower()
    ext_hit = next((ext for ext in SENSITIVE_FILE_EXTENSIONS if low_path.endswith(ext)), None)

    findings: list[str] = []
    if host_ent >= 3.8:
        findings.append(f"Elevated hostname Shannon entropy ({host_ent:.2f} bits/char) suggests randomized/DGA-like tokens.")
    if is_shortener:
        findings.append(f"Hostname '{host}' is a known URL shortener that obscures the final destination.")
    if non_std_port:
        findings.append(f"URL specifies non-standard HTTP/HTTPS port ({port}).")
    if has_at:
        findings.append("Authority section contains '@' credential delimiter (potential visual host masking).")
    if ext_hit:
        findings.append(f"URL path ends with executable/installer extension '{ext_hit}'.")
    if q_count >= 4:
        findings.append(f"Query string carries {q_count} parameters (redirect/token-passing pattern).")
    if not findings:
        findings.append("No high-entropy tokens, URL shorteners, non-standard ports, or executable payloads detected.")

    return URLForensicsReport(
        hostname_entropy=host_ent,
        path_query_entropy=pq_ent,
        path_depth=depth,
        query_param_count=q_count,
        explicit_port=port,
        has_non_standard_port=non_std_port,
        is_url_shortener=is_shortener,
        has_userinfo_at=has_at,
        suspicious_file_extension=ext_hit,
        findings=tuple(findings),
    )
