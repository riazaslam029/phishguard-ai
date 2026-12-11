"""Static HTML parser & deterministic webpage feature extraction (never executes JS)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import urlparse

import pandas as pd

from phishguard.features import (
    HYBRID_FEATURES,
    HYBRID_UNAVAILABLE_FROM_HTML,
    HYBRID_WEBPAGE_FEATURES,
    URL_ONLY_FEATURES,
    extract_url_features,
)
from phishguard.safe_fetcher import SafeFetchResult, safe_fetch_html

_SOCIAL_DOMAINS = (
    "facebook.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "linkedin.com",
    "youtube.com",
    "tiktok.com",
    "github.com",
    "pinterest.com",
)
_BANK_RE = re.compile(r"\b(bank|banking|iban|swift|routing|account\s+number|wire\s+transfer)\b", re.I)
_PAY_RE = re.compile(r"\b(pay|payment|checkout|billing|invoice|credit\s*card|debit|paypal|stripe)\b", re.I)
_CRYPTO_RE = re.compile(r"\b(crypto|bitcoin|btc|ethereum|eth|wallet|metamask|blockchain|usdt)\b", re.I)
_COPYRIGHT_RE = re.compile(r"(©|&copy;|\bcopyright\b)", re.I)
_POPUP_RE = re.compile(r"(window\.open\s*\(|\balert\s*\(|\bconfirm\s*\(|\bprompt\s*\()", re.I)


class _StaticDOMParser(HTMLParser):
    """Lightweight stdlib HTMLParser resilient to malformed HTML; executes zero JavaScript."""

    def __init__(self, page_host: str) -> None:
        super().__init__(convert_charrefs=True)
        self.page_host = page_host.lower()
        self.in_title = False
        self.in_script = False
        self.in_style = False
        self.title_chunks: list[str] = []
        self.text_chunks: list[str] = []

        self.has_favicon = False
        self.has_description = False
        self.is_responsive = False
        self.iframe_count = 0
        self.image_count = 0
        self.css_count = 0
        self.js_count = 0
        self.form_external_submit = False
        self.has_submit_button = False
        self.has_hidden_fields = False
        self.has_password_field = False
        self.self_ref_count = 0
        self.empty_ref_count = 0
        self.external_ref_count = 0
        self.has_social_net = False
        self.in_form = False

    @staticmethod
    def _attr_map(attrs: list[tuple[str, str | None]]) -> dict[str, str]:
        return {k.lower(): (v or "") for k, v in attrs if k}

    def _classify_url_ref(self, ref: str) -> str:
        r = ref.strip()
        if not r or r == "#" or r.lower().startswith(("javascript:", "mailto:", "tel:")):
            return "empty"
        if any(dom in r.lower() for dom in _SOCIAL_DOMAINS):
            self.has_social_net = True
        if r.startswith(("/", "./", "../", "?")):
            return "self"
        if "://" in r or r.startswith("//"):
            parsed = urlparse(f"https:{r}" if r.startswith("//") else r)
            host = (parsed.hostname or "").lower()
            if not host or host == self.page_host or host.endswith(f".{self.page_host}"):
                return "self"
            return "external"
        return "self"

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        amap = self._attr_map(attrs)

        if t == "title":
            self.in_title = True
        elif t == "script":
            self.in_script = True
            self.js_count += 1
        elif t == "style":
            self.in_style = True
            self.css_count += 1
        elif t == "link":
            rel = amap.get("rel", "").lower()
            if "icon" in rel:
                self.has_favicon = True
            if "stylesheet" in rel:
                self.css_count += 1
        elif t == "meta":
            name = amap.get("name", "").lower()
            if name == "description" and amap.get("content", "").strip():
                self.has_description = True
            elif name == "viewport" and amap.get("content", "").strip():
                self.is_responsive = True
        elif t == "iframe":
            self.iframe_count += 1
        elif t == "img":
            self.image_count += 1
        elif t == "form":
            self.in_form = True
            action = amap.get("action", "").strip()
            if action and self._classify_url_ref(action) == "external":
                self.form_external_submit = True
        elif t == "input":
            itype = amap.get("type", "text").lower()
            if itype == "password":
                self.has_password_field = True
            elif itype == "hidden":
                self.has_hidden_fields = True
            elif itype in ("submit", "image"):
                self.has_submit_button = True
        elif t == "button":
            btype = amap.get("type", "submit" if self.in_form else "button").lower()
            if btype == "submit":
                self.has_submit_button = True
        elif t == "a":
            href = amap.get("href", "")
            kind = self._classify_url_ref(href)
            if kind == "empty":
                self.empty_ref_count += 1
            elif kind == "self":
                self.self_ref_count += 1
            else:
                self.external_ref_count += 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self.in_title = False
        elif t == "script":
            self.in_script = False
        elif t == "style":
            self.in_style = False
        elif t == "form":
            self.in_form = False

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_chunks.append(data)
        elif not self.in_script and not self.in_style:
            self.text_chunks.append(data)


def _compute_title_match_score(target_str: str, title: str) -> float:
    """Compute token overlap percentage (0-100) between a domain/URL core and page title."""
    if not target_str or not title:
        return 0.0
    words = [w for w in re.sub(r"[^a-z0-9\s]", " ", title.lower()).split() if len(w) >= 2]
    matched = sum(len(w) for w in set(words) if w in target_str)
    return round(min(100.0, matched / max(1, len(target_str)) * 100.0), 6)


def extract_webpage_features_from_html(
    html_text: str,
    url: str,
    had_redirect: int = 0,
    self_redirect: int = 0,
) -> dict[str, int | float]:
    """Deterministically extract the 27 supported webpage features from static HTML."""
    parsed_u = urlparse(url)
    host = (parsed_u.hostname or "").lower()
    parser = _StaticDOMParser(page_host=host)
    parser.feed(html_text)
    parser.close()

    lines = html_text.splitlines()
    line_count = len(lines) if lines else (1 if html_text else 0)
    largest_line = max((len(ln) for ln in lines), default=0)

    title_str = " ".join(parser.title_chunks).strip()
    has_title = int(bool(title_str))

    sld = host[4:] if host.startswith("www.") else host
    domain_core = sld.rsplit(".", 1)[0] if "." in sld else sld
    domain_title_score = _compute_title_match_score(domain_core, title_str)
    url_core = re.sub(r"^https?://(?:www\.)?", "", url.lower())
    url_title_score = _compute_title_match_score(url_core, title_str)

    visible_text = " ".join([title_str] + parser.text_chunks)
    is_responsive = int(parser.is_responsive or ("@media" in html_text.lower()))
    n_popup = len(_POPUP_RE.findall(html_text))

    return {
        "LineOfCode": int(line_count),
        "LargestLineLength": int(largest_line),
        "HasTitle": int(has_title),
        "DomainTitleMatchScore": float(domain_title_score),
        "URLTitleMatchScore": float(url_title_score),
        "HasFavicon": int(parser.has_favicon),
        "IsResponsive": int(is_responsive),
        "NoOfURLRedirect": int(had_redirect),
        "NoOfSelfRedirect": int(self_redirect),
        "HasDescription": int(parser.has_description),
        "NoOfPopup": int(n_popup),
        "NoOfiFrame": int(parser.iframe_count),
        "HasExternalFormSubmit": int(parser.form_external_submit),
        "HasSocialNet": int(parser.has_social_net),
        "HasSubmitButton": int(parser.has_submit_button),
        "HasHiddenFields": int(parser.has_hidden_fields),
        "HasPasswordField": int(parser.has_password_field),
        "Bank": int(bool(_BANK_RE.search(visible_text))),
        "Pay": int(bool(_PAY_RE.search(visible_text))),
        "Crypto": int(bool(_CRYPTO_RE.search(visible_text))),
        "HasCopyrightInfo": int(bool(_COPYRIGHT_RE.search(html_text))),
        "NoOfImage": int(parser.image_count),
        "NoOfCSS": int(parser.css_count),
        "NoOfJS": int(parser.js_count),
        "NoOfSelfRef": int(parser.self_ref_count),
        "NoOfEmptyRef": int(parser.empty_ref_count),
        "NoOfExternalRef": int(parser.external_ref_count),
    }


@dataclass
class HybridExtractionResult:
    """Complete URL + static HTML extraction output without fabricated defaults."""

    fetch_result: SafeFetchResult
    url_features: dict[str, int | float]
    webpage_features: dict[str, int | float] | None
    hybrid_features_df: pd.DataFrame | None
    unavailable_features: dict[str, str]


def extract_hybrid_features(
    url: str,
    fetcher: Callable[..., SafeFetchResult] = safe_fetch_html,
) -> HybridExtractionResult:
    """Extract URL-only features and, if safe fetch succeeds, static HTML webpage features."""
    url_feats = extract_url_features(url)
    fetch_res = fetcher(url)
    if not fetch_res.success or fetch_res.html_text is None:
        return HybridExtractionResult(
            fetch_result=fetch_res,
            url_features=url_feats,
            webpage_features=None,
            hybrid_features_df=None,
            unavailable_features={
                **HYBRID_UNAVAILABLE_FROM_HTML,
                "All 27 HTML Features": f"Webpage fetch unavailable: {fetch_res.error_reason}",
            },
        )

    web_feats = extract_webpage_features_from_html(
        html_text=fetch_res.html_text,
        url=fetch_res.final_url,
        had_redirect=fetch_res.had_redirect,
        self_redirect=fetch_res.self_redirect,
    )
    combined = {**url_feats, **web_feats}
    df_hybrid = pd.DataFrame([combined], columns=HYBRID_FEATURES)
    for col in URL_ONLY_FEATURES:
        if col in ("CharContinuationRate", "ObfuscationRatio", "LetterRatioInURL", "DegitRatioInURL", "SpacialCharRatioInURL"):
            df_hybrid[col] = df_hybrid[col].astype("float64")
        else:
            df_hybrid[col] = df_hybrid[col].astype("int64")
    for col in HYBRID_WEBPAGE_FEATURES:
        if col in ("DomainTitleMatchScore", "URLTitleMatchScore"):
            df_hybrid[col] = df_hybrid[col].astype("float64")
        else:
            df_hybrid[col] = df_hybrid[col].astype("int64")

    return HybridExtractionResult(
        fetch_result=fetch_res,
        url_features=url_feats,
        webpage_features=web_feats,
        hybrid_features_df=df_hybrid,
        unavailable_features=dict(HYBRID_UNAVAILABLE_FROM_HTML),
    )
