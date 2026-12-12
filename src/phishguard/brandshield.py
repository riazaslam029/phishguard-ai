"""BrandShield — Independent rule-based brand impersonation & lookalike domain detector.

Operates purely offline as a complementary security intelligence layer alongside
PhishGuard AI's ML models without altering any ML feature schema, training pipeline,
probabilities, conformal sets, or historical benchmarks.
"""

from __future__ import annotations

import ipaddress
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

import idna

from phishguard.config import PROJECT_ROOT

DEFAULT_BRANDS_PATH: Path = PROJECT_ROOT / "config" / "brands.json"

# Public Suffix List-aware multi-label suffixes (ccSLDs & shared hosting platforms)
_MULTI_PART_PUBLIC_SUFFIXES: frozenset[str] = frozenset(
    {
        "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk",
        "com.au", "net.au", "org.au", "edu.au", "gov.au",
        "com.pk", "org.pk", "edu.pk", "gov.pk", "net.pk",
        "co.in", "org.in", "ac.in", "gov.in", "net.in",
        "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp",
        "com.br", "org.br", "gov.br", "net.br",
        "co.za", "org.za", "co.nz", "org.nz",
        "com.sg", "com.cn", "co.kr", "com.mx", "co.id", "com.tr",
        "com.hk", "com.tw", "com.my", "com.sa", "com.ae",
        # Shared hosting / dynamic DNS platforms where subdomains are independent tenants
        "firebaseapp.com", "web.app", "herokuapp.com", "github.io",
        "pages.dev", "workers.dev", "blogspot.com", "wordpress.com",
        "azurewebsites.net", "cloudfront.net", "duckdns.org", "s3.amazonaws.com",
    }
)

# Common cross-script and Latin-extended homoglyph confusables -> ASCII skeleton
_CONFUSABLE_MAP: dict[str, str] = {
    # Cyrillic
    "\u0430": "a", "\u0410": "a",
    "\u0435": "e", "\u0415": "e",
    "\u0456": "i", "\u0406": "i",
    "\u0458": "j", "\u0408": "j",
    "\u043e": "o", "\u041e": "o",
    "\u0440": "p", "\u0420": "p",
    "\u0441": "c", "\u0421": "c",
    "\u0443": "y", "\u0423": "y",
    "\u0445": "x", "\u0425": "x",
    "\u043a": "k", "\u041a": "k",
    "\u043c": "m", "\u041c": "m",
    "\u043d": "h", "\u041d": "h",
    "\u0442": "t", "\u0422": "t",
    "\u0432": "b", "\u0412": "b",
    "\u0455": "s", "\u0405": "s",
    "\u04bb": "h",
    "\u0501": "d",
    "\u051b": "q",
    "\u051d": "w",
    # Greek
    "\u03b1": "a", "\u0391": "a",
    "\u03b2": "b", "\u0392": "b",
    "\u03b5": "e", "\u0395": "e",
    "\u03b9": "i", "\u0399": "i",
    "\u03ba": "k", "\u039a": "k",
    "\u03bd": "v",
    "\u03bf": "o", "\u039f": "o",
    "\u03c1": "p", "\u03a1": "p",
    "\u03c4": "t", "\u03a4": "t",
    "\u03c5": "u",
    "\u03c7": "x", "\u03a7": "x",
    # Latin lookalikes / diacritics / mathematical symbols
    "\u0131": "i",  # dotless i
    "\u0237": "j",  # dotless j
    "\u0261": "g",  # script g
    "\u2113": "l",  # script l
    "\u0142": "l",  # l with stroke
    "\u00f8": "o",  # o with stroke
    "\u00df": "ss",
}

_LEET_SINGLE_CHAR: dict[str, str] = {
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
}

_DISCLAIMER_FLAGGED = (
    "Advisory: BrandShield indicators highlight potential lookalike or impersonation patterns, "
    "but rule-based heuristics do not independently prove malicious intent and cannot detect every attack."
)
_DISCLAIMER_CLEAR = (
    "No known brand impersonation indicators were detected against the configured brand registry. "
    "This is NOT proof that the URL is safe; unknown brands, zero-day campaigns, or non-impersonation threats may still exist."
)
_DISCLAIMER_OFFICIAL = (
    "Hostname matches a configured official domain for this brand. "
    "An official domain match does not guarantee page safety (e.g., compromised sub-pages or open redirects)."
)


@dataclass(frozen=True)
class BrandEntry:
    """Single brand specification loaded from config/brands.json."""

    canonical_name: str
    brand_tokens: tuple[str, ...]
    official_domains: tuple[str, ...]


@dataclass(frozen=True)
class BrandRegistry:
    """Configurable collection of monitored brands and suspicious keywords."""

    brands: tuple[BrandEntry, ...]
    suspicious_keywords: tuple[str, ...]


@dataclass(frozen=True)
class BrandShieldResult:
    """Structured BrandShield security intelligence output."""

    is_valid_host: bool
    raw_url: str
    hostname: str
    decoded_hostname: str
    registrable_domain: str
    subdomain: str
    detected_brand: str | None
    is_official_domain: bool
    similarity_score: float | None
    detected_techniques: tuple[str, ...] = field(default_factory=tuple)
    suspicious_keywords_found: tuple[str, ...] = field(default_factory=tuple)
    evidence: tuple[str, ...] = field(default_factory=tuple)
    risk_level: Literal["Low", "Medium", "High"] = "Low"
    summary: str = ""
    disclaimer: str = _DISCLAIMER_CLEAR


def load_brand_registry(path: Path = DEFAULT_BRANDS_PATH) -> BrandRegistry:
    """Load configurable brands and suspicious keywords from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Brand registry file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    brands = tuple(
        BrandEntry(
            canonical_name=str(item["canonical_name"]),
            brand_tokens=tuple(str(t).lower() for t in item.get("brand_tokens", [])),
            official_domains=tuple(str(d).lower().lstrip(".") for d in item.get("official_domains", [])),
        )
        for item in raw.get("brands", [])
    )
    keywords = tuple(str(k).lower() for k in raw.get("suspicious_keywords", []))
    return BrandRegistry(brands=brands, suspicious_keywords=keywords)


def extract_hostname_safe(raw_url: str) -> tuple[str, str]:
    """Safely extract hostname and normalized path/query without network I/O.

    Returns `(hostname, path_and_query)`. Returns `("", "")` on empty or unparseable input.
    """
    if not isinstance(raw_url, str):
        return "", ""
    cleaned = raw_url.strip()
    if not cleaned:
        return "", ""

    # Reject scheme:payload inputs without authority (e.g. javascript:, data:, file:, mailto:)
    if "://" not in cleaned and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", cleaned):
        return "", ""

    candidate = cleaned if "://" in cleaned else f"http://{cleaned}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return "", ""

    scheme = parsed.scheme.lower()
    if "://" in cleaned and scheme not in ("http", "https"):
        return "", ""

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return "", ""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if "." not in host:
            return "", ""
    pq = unquote(f"{parsed.path or ''}?{parsed.query or ''}").lower()
    return host, pq


def extract_registrable_domain(hostname: str) -> tuple[str, str, str]:
    """Identify registrable domain (eTLD+1), SLD core label, and subdomain using PSL rules.

    Examples:
        `www.paypal.com` -> `("paypal.com", "paypal", "www")`
        `login.paypal.co.uk` -> `("paypal.co.uk", "paypal", "login")`
        `paypal-login.attacker.com` -> `("attacker.com", "attacker", "paypal-login")`
    """
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return "", "", ""
    try:
        ipaddress.ip_address(host)
        return host, host, ""
    except ValueError:
        pass

    labels = [lbl for lbl in host.split(".") if lbl]
    if len(labels) < 2:
        return host, host, ""

    # Check 3-label and 2-label public/shared suffixes first
    if len(labels) >= 4 and ".".join(labels[-3:]) in _MULTI_PART_PUBLIC_SUFFIXES:
        reg = ".".join(labels[-4:])
        sld = labels[-4]
        sub = ".".join(labels[:-4])
        return reg, sld, sub

    if len(labels) >= 3 and ".".join(labels[-2:]) in _MULTI_PART_PUBLIC_SUFFIXES:
        reg = ".".join(labels[-3:])
        sld = labels[-3]
        sub = ".".join(labels[:-3])
        return reg, sld, sub

    reg = ".".join(labels[-2:])
    sld = labels[-2]
    sub = ".".join(labels[:-2])
    return reg, sld, sub


def _char_to_ascii_skeleton(ch: str) -> tuple[str, bool]:
    """Map a single character to its ASCII visual skeleton and indicate if it was confusable."""
    if ch in _CONFUSABLE_MAP:
        return _CONFUSABLE_MAP[ch], True
    if ch.isascii():
        return ch, False
    # Strip combining marks / NFKD decomposition (e.g., á -> a, é -> e)
    decomposed = unicodedata.normalize("NFKD", ch)
    ascii_chars = "".join(c for c in decomposed if c.isascii() and c.isalnum())
    if ascii_chars:
        return ascii_chars.lower(), True
    return ch, True


def normalize_unicode_and_punycode(hostname: str) -> tuple[str, str, bool, bool, list[str]]:
    """Decode punycode (xn--) labels and build an ASCII visual skeleton for homoglyph checks.

    Returns `(decoded_hostname, ascii_skeleton, has_punycode, has_non_ascii_or_confusable, confusable_notes)`.
    """
    if not hostname:
        return "", "", False, False, []

    labels = hostname.split(".")
    decoded_labels: list[str] = []
    has_punycode = False

    for lbl in labels:
        if lbl.startswith("xn--"):
            has_punycode = True
            try:
                decoded_lbl = idna.decode(lbl)
            except idna.IDNAError:
                decoded_lbl = lbl
            decoded_labels.append(decoded_lbl)
        else:
            decoded_labels.append(lbl)

    decoded_host = ".".join(decoded_labels)
    skeleton_chars: list[str] = []
    confusable_notes: list[str] = []
    has_non_ascii = False

    for ch in decoded_host:
        if not ch.isascii():
            has_non_ascii = True
        mapped, is_conf = _char_to_ascii_skeleton(ch)
        skeleton_chars.append(mapped)
        if is_conf and len(confusable_notes) < 6:
            try:
                uname = unicodedata.name(ch)
            except ValueError:
                uname = f"U+{ord(ch):04X}"
            confusable_notes.append(f"'{ch}' ({uname}) -> '{mapped}'")

    return decoded_host, "".join(skeleton_chars), has_punycode, has_non_ascii, confusable_notes


def normalize_leetspeak(token: str) -> tuple[str, list[str]]:
    """Normalize common digit/symbol/digraph character substitutions to canonical letters."""
    low = token.lower()
    notes: list[str] = []
    out = low
    for src, dst in _LEET_SINGLE_CHAR.items():
        if src in out:
            notes.append(f"'{src}' -> '{dst}'")
            out = out.replace(src, dst)

    # Digraph visual substitutions (e.g., rnicrosoft -> microsoft, vv -> w)
    if "rn" in out:
        notes.append("'rn' -> 'm'")
        out = out.replace("rn", "m")
    if "vv" in out:
        notes.append("'vv' -> 'w'")
        out = out.replace("vv", "w")
    return out, notes


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def levenshtein_similarity(a: str, b: str) -> float:
    """Normalized Levenshtein similarity in [0.0, 1.0]."""
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return round(1.0 - (levenshtein_distance(a, b) / max_len), 4)


def _is_official_brand_host(registrable_domain: str, hostname: str, entry: BrandEntry) -> bool:
    """Return True strictly when ASCII hostname resolves cleanly to an official brand domain."""
    if not hostname.isascii():
        return False
    for off in entry.official_domains:
        if registrable_domain == off or hostname == off or hostname.endswith(f".{off}"):
            return True
    return False


def _token_variants_in_text(text: str) -> list[str]:
    """Extract alphanumeric/hyphen sub-tokens from a domain label or path."""
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def analyze_brand_impersonation(
    raw_url: str,
    registry: BrandRegistry | None = None,
) -> BrandShieldResult:
    """Run offline BrandShield lookalike and impersonation analysis on a URL."""
    if registry is None:
        registry = load_brand_registry()

    host, path_query = extract_hostname_safe(raw_url)
    if not host:
        return BrandShieldResult(
            is_valid_host=False,
            raw_url=str(raw_url),
            hostname="",
            decoded_hostname="",
            registrable_domain="",
            subdomain="",
            detected_brand=None,
            is_official_domain=False,
            similarity_score=None,
            detected_techniques=(),
            suspicious_keywords_found=(),
            evidence=("Invalid or unsupported URL syntax; no hostname could be extracted.",),
            risk_level="Low",
            summary="No valid hostname extracted for BrandShield analysis.",
            disclaimer=_DISCLAIMER_CLEAR,
        )

    decoded_host, skeleton_host, has_punycode, has_non_ascii, conf_notes = normalize_unicode_and_punycode(host)
    reg_domain, sld, subdomain = extract_registrable_domain(skeleton_host)
    raw_reg_domain, _, _ = extract_registrable_domain(host)

    # Suspicious auth/urgency keywords across host, subdomain, and path
    full_surface = f"{skeleton_host}{path_query}"
    kw_found = tuple(
        sorted({kw for kw in registry.suspicious_keywords if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", full_surface)})
    )

    # 1. Official brand domain check (only when raw host is pure ASCII and matches official domain)
    for entry in registry.brands:
        if _is_official_brand_host(raw_reg_domain, host, entry):
            return BrandShieldResult(
                is_valid_host=True,
                raw_url=raw_url,
                hostname=host,
                decoded_hostname=decoded_host,
                registrable_domain=raw_reg_domain,
                subdomain=extract_registrable_domain(host)[2],
                detected_brand=entry.canonical_name,
                is_official_domain=True,
                similarity_score=1.0,
                detected_techniques=(),
                suspicious_keywords_found=kw_found,
                evidence=(f"Verified official domain '{raw_reg_domain}' for {entry.canonical_name}.",),
                risk_level="Low",
                summary=f"Official {entry.canonical_name} domain ({raw_reg_domain}). No impersonation detected.",
                disclaimer=_DISCLAIMER_OFFICIAL,
            )

    # 2. Evaluate all impersonation techniques against every brand in registry
    best_brand: str | None = None
    best_sim: float | None = None
    best_score_rank = -1.0
    best_techniques: list[str] = []
    best_evidence: list[str] = []

    sld_tokens = _token_variants_in_text(sld)
    sub_tokens = _token_variants_in_text(subdomain)
    path_tokens = _token_variants_in_text(path_query)

    for entry in registry.brands:
        techniques: list[str] = []
        evidence: list[str] = []
        brand_sim: float | None = None

        for btok in entry.brand_tokens:
            # A. Homoglyph / Confusable & Punycode checks on SLD or subdomain
            if (has_non_ascii or has_punycode) and (btok in sld or btok in subdomain):
                if has_non_ascii:
                    techniques.append("Homoglyph / Unicode Confusable")
                    evidence.append(
                        f"Non-ASCII confusable characters in '{decoded_host}' skeletonize to '{btok}' ({', '.join(conf_notes)})."
                    )
                if has_punycode:
                    techniques.append("Punycode / IDN Domain")
                    evidence.append(f"Punycode domain '{host}' decodes to '{decoded_host}', resembling '{btok}'.")

            # B. Character substitution (leetspeak) in SLD or SLD sub-tokens
            leet_targets = [sld] + sld_tokens
            for cand in leet_targets:
                if cand == btok:
                    continue
                norm_cand, leet_notes = normalize_leetspeak(cand)
                if leet_notes and (norm_cand == btok or (len(btok) >= 5 and btok in norm_cand)):
                    techniques.append("Character Substitution (Leetspeak)")
                    sim_val = levenshtein_similarity(cand, btok)
                    brand_sim = max(brand_sim or 0.0, sim_val)
                    evidence.append(
                        f"Registrable domain token '{cand}' mimics '{btok}' via substitution ({', '.join(leet_notes)})."
                    )

            # C. Typosquatting via Levenshtein edit distance on SLD or SLD sub-tokens
            if len(btok) >= 4:
                for cand in [sld] + sld_tokens:
                    if cand == btok:
                        if not (has_non_ascii or has_punycode) and reg_domain not in entry.official_domains:
                            # Exact brand name under different TLD or compound SLD (e.g., paypal.evil.org or paypal-secure.com)
                            techniques.append("Lookalike Domain / Brand in Registrable Domain")
                            brand_sim = max(brand_sim or 0.0, 1.0)
                            evidence.append(
                                f"Registrable domain '{raw_reg_domain}' uses brand token '{btok}' outside official domains."
                            )
                        continue
                    dist = levenshtein_distance(cand, btok)
                    sim = levenshtein_similarity(cand, btok)
                    max_dist = 1 if len(btok) <= 5 else 2
                    if 1 <= dist <= max_dist and sim >= 0.75:
                        techniques.append("Typosquatting (Levenshtein Similarity)")
                        brand_sim = max(brand_sim or 0.0, sim)
                        evidence.append(
                            f"Domain label '{cand}' is edit-distance {dist} from '{btok}' (similarity {sim:.2%})."
                        )

            # D. Subdomain impersonation (e.g., paypal-login.attacker.com)
            if subdomain:
                sub_leet, sub_leet_notes = normalize_leetspeak(subdomain)
                if btok in subdomain or btok in sub_tokens or (sub_leet_notes and btok in sub_leet):
                    techniques.append("Subdomain Brand Impersonation")
                    brand_sim = max(brand_sim or 0.0, 1.0 if btok in subdomain else 0.85)
                    evidence.append(
                        f"Brand '{btok}' appears in subdomain '{subdomain}' while registrable domain is '{raw_reg_domain}'."
                    )

            # E. Brand in URL path on third-party domain
            if path_query and (btok in path_tokens or btok in path_query):
                techniques.append("Brand Keyword in URL Path (Third-Party Host)")
                evidence.append(
                    f"Brand '{btok}' appears in URL path while registered domain is '{raw_reg_domain}' (path mention alone is not proof of phishing)."
                )

        if techniques:
            # F. Brand + authentication/urgency keyword combo
            if kw_found:
                techniques.append("Brand + Authentication Keyword Combination")
                evidence.append(
                    f"Brand '{entry.canonical_name}' paired with sensitive keywords: {', '.join(kw_found)}."
                )

            uniq_tech = list(dict.fromkeys(techniques))
            # Rank candidate brands so direct domain/subdomain spoofing beats incidental path mention
            rank = len(uniq_tech) * 10 + (brand_sim or 0.0)
            if "Brand Keyword in URL Path (Third-Party Host)" in uniq_tech and len(uniq_tech) == 1:
                rank = 1.0
            if rank > best_score_rank:
                best_score_rank = rank
                best_brand = entry.canonical_name
                best_sim = brand_sim
                best_techniques = uniq_tech
                best_evidence = list(dict.fromkeys(evidence))

    # 3. Handle unknown-brand Punycode / Homoglyph domains even if no configured brand matched
    if best_brand is None and (has_non_ascii or has_punycode):
        techs: list[str] = []
        evids: list[str] = []
        if has_non_ascii:
            techs.append("Homoglyph / Unicode Confusable")
            evids.append(f"Hostname contains non-ASCII characters: '{decoded_host}' ({', '.join(conf_notes)}).")
        if has_punycode:
            techs.append("Punycode / IDN Domain")
            evids.append(f"Hostname uses Punycode IDN encoding: '{host}' -> '{decoded_host}'.")
        if kw_found:
            techs.append("Authentication Keywords on IDN Host")
            evids.append(f"Sensitive keywords present: {', '.join(kw_found)}.")

        risk: Literal["Low", "Medium", "High"] = "High" if (has_non_ascii and kw_found) else "Medium"
        return BrandShieldResult(
            is_valid_host=True,
            raw_url=raw_url,
            hostname=host,
            decoded_hostname=decoded_host,
            registrable_domain=raw_reg_domain,
            subdomain=extract_registrable_domain(host)[2],
            detected_brand=None,
            is_official_domain=False,
            similarity_score=None,
            detected_techniques=tuple(techs),
            suspicious_keywords_found=kw_found,
            evidence=tuple(evids),
            risk_level=risk,
            summary=f"Internationalized / non-ASCII domain '{decoded_host}' flagged for IDN inspection (no specific configured brand matched).",
            disclaimer=_DISCLAIMER_FLAGGED,
        )

    if best_brand is None:
        return BrandShieldResult(
            is_valid_host=True,
            raw_url=raw_url,
            hostname=host,
            decoded_hostname=decoded_host,
            registrable_domain=raw_reg_domain,
            subdomain=extract_registrable_domain(host)[2],
            detected_brand=None,
            is_official_domain=False,
            similarity_score=None,
            detected_techniques=(),
            suspicious_keywords_found=kw_found,
            evidence=("No configured brand impersonation or lookalike indicators matched this hostname/path.",),
            risk_level="Low",
            summary="No known brand impersonation indicators detected.",
            disclaimer=_DISCLAIMER_CLEAR,
        )

    # 4. Determine calibrated rule-based risk level (High / Medium / Low)
    tech_set = set(best_techniques)
    high_signals = {
        "Homoglyph / Unicode Confusable",
        "Character Substitution (Leetspeak)",
        "Typosquatting (Levenshtein Similarity)",
        "Lookalike Domain / Brand in Registrable Domain",
        "Subdomain Brand Impersonation",
    }
    if tech_set & high_signals:
        if kw_found or len(tech_set & high_signals) >= 2 or "Subdomain Brand Impersonation" in tech_set or "Homoglyph / Unicode Confusable" in tech_set or "Character Substitution (Leetspeak)" in tech_set or "Typosquatting (Levenshtein Similarity)" in tech_set:
            risk_level: Literal["Low", "Medium", "High"] = "High"
        else:
            risk_level = "Medium"
    elif "Brand Keyword in URL Path (Third-Party Host)" in tech_set:
        # Path mention alone without host/subdomain spoofing: Medium only if auth keywords also appear, else Low
        risk_level = "Medium" if kw_found else "Low"
    else:
        risk_level = "Medium"

    return BrandShieldResult(
        is_valid_host=True,
        raw_url=raw_url,
        hostname=host,
        decoded_hostname=decoded_host,
        registrable_domain=raw_reg_domain,
        subdomain=extract_registrable_domain(host)[2],
        detected_brand=best_brand,
        is_official_domain=False,
        similarity_score=best_sim,
        detected_techniques=tuple(best_techniques),
        suspicious_keywords_found=kw_found,
        evidence=tuple(best_evidence),
        risk_level=risk_level,
        summary=f"Potential {best_brand} impersonation indicator(s) on third-party domain '{raw_reg_domain}' (Risk: {risk_level}).",
        disclaimer=_DISCLAIMER_FLAGGED,
    )
