"""SSRF-hardened, DNS-rebinding-resistant static HTML fetcher for Hybrid Phishing Scanning.

Security guarantees:
- Explicitly invoked only when the user enables Hybrid Scan.
- Allows strictly http:// and https:// schemes (no file://, javascript:, data:, ftp://).
- Rejects URLs containing embedded username/password credentials.
- Rejects localhost, *.local, *.internal, and any raw or DNS-resolved private, loopback,
  link-local, multicast, reserved, or unspecified IPv4/IPv6 addresses.
- Prevents DNS rebinding by resolving DNS once, validating ALL returned IPs, and
  connecting directly to the validated IP socket while preserving Host + TLS SNI.
- Enforces strict TLS certificate verification (CERT_REQUIRED + check_hostname).
- Manually validates every redirect target (max_redirects=3) instead of auto-following.
- Enforces strict timeouts, HTML-only Content-Type allowlist, and 1.5 MB byte cap.
- Sends zero cookies, credentials, or authentication headers; executes zero JavaScript.
"""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urljoin, urlparse

from phishguard.features import validate_url

DEFAULT_TIMEOUT_SEC: float = 5.0
MAX_REDIRECTS: int = 3
MAX_HTML_BYTES: int = 1_500_000  # 1.5 MB cap
ALLOWED_CONTENT_TYPES: tuple[str, ...] = ("text/html", "application/xhtml+xml")
USER_AGENT: str = "PhishGuard-Static-Inspector/1.0 (Academic Research; No-JS)"

_PROHIBITED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".arpa", ".lan", ".home")


class FetchSecurityError(ValueError):
    """Raised when a URL or redirect/DNS target violates SSRF or transport policy."""


@dataclass(frozen=True)
class SafeFetchResult:
    """Structured outcome of a safe static HTML retrieval attempt."""

    success: bool
    initial_url: str
    final_url: str
    http_status: int | None
    redirect_count: int
    had_redirect: int
    self_redirect: int
    content_type: str
    bytes_read: int
    html_text: str | None
    error_reason: str = ""
    blocked_by_security: bool = False


def is_public_routable_ip(ip_str: str) -> bool:
    """Return True strictly if ip_str is a globally routable public IPv4/IPv6 address."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:127.0.0.1)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return False
    return True


def _assert_safe_hostname_syntax(hostname: str) -> None:
    low = hostname.strip().lower().rstrip(".")
    if not low or low == "localhost" or any(low.endswith(s) for s in _PROHIBITED_HOST_SUFFIXES):
        raise FetchSecurityError("Target hostname is prohibited (localhost or internal domain).")

    # If hostname is an IP literal, validate it immediately
    try:
        ipaddress.ip_address(low)
    except ValueError:
        return
    if not is_public_routable_ip(low):
        raise FetchSecurityError("Target IP address is prohibited (loopback, private, or reserved).")


def resolve_and_validate_host(
    hostname: str,
    port: int,
    resolver: Callable[..., list] = socket.getaddrinfo,
) -> list[tuple[int, str]]:
    """Resolve hostname via DNS and validate EVERY returned IP address before connecting."""
    _assert_safe_hostname_syntax(hostname)
    try:
        records = resolver(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FetchSecurityError(f"DNS resolution failed for host: {exc}") from exc

    validated: list[tuple[int, str]] = []
    seen_ips: set[str] = set()
    for family, _socktype, _proto, _canonname, sockaddr in records:
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split("%")[0]
        if not is_public_routable_ip(ip_str):
            raise FetchSecurityError(
                "Resolved IP address is prohibited (private, loopback, link-local, or reserved)."
            )
        if ip_str not in seen_ips:
            seen_ips.add(ip_str)
            validated.append((family, ip_str))

    if not validated:
        raise FetchSecurityError("DNS returned no routable public IP addresses.")
    return validated


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection connecting directly to a pre-validated IP to prevent DNS rebinding."""

    def __init__(self, target_ip: str, port: int, timeout: float) -> None:
        super().__init__(target_ip, port=port, timeout=timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection connecting to a pre-validated IP while enforcing TLS SNI & cert verification."""

    def __init__(
        self,
        target_ip: str,
        sni_hostname: str,
        port: int,
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(target_ip, port=port, timeout=timeout, context=context)
        self._sni_hostname = sni_hostname
        self._pinned_ip = target_ip
        self._pinned_port = port

    def connect(self) -> None:
        sock = socket.create_connection((self._pinned_ip, self._pinned_port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self._sni_hostname)


def _make_strict_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    return ctx


def _single_hop_request(
    url: str,
    timeout: float,
    max_bytes: int,
    resolver: Callable[..., list] = socket.getaddrinfo,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urlparse(url)
    if parsed.username is not None or parsed.password is not None:
        raise FetchSecurityError("URLs containing embedded credentials are not permitted.")

    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").strip().lower()
    port = parsed.port or (443 if scheme == "https" else 80)

    resolved = resolve_and_validate_host(hostname, port, resolver=resolver)
    _family, pinned_ip = resolved[0]

    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    host_header = hostname if parsed.port is None else f"{hostname}:{port}"
    headers = {
        "Host": host_header,
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        "Accept-Encoding": "identity",
        "Connection": "close",
    }

    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = _PinnedHTTPSConnection(
            target_ip=pinned_ip,
            sni_hostname=hostname,
            port=port,
            timeout=timeout,
            context=_make_strict_ssl_context(),
        )
    else:
        conn = _PinnedHTTPConnection(target_ip=pinned_ip, port=port, timeout=timeout)

    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        status = int(resp.status)

        # Redirect responses do not need body download
        if status in (301, 302, 303, 307, 308):
            return status, resp_headers, b""

        ctype = resp_headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype not in ALLOWED_CONTENT_TYPES:
            raise FetchSecurityError(
                f"Rejected non-HTML Content-Type '{ctype or 'unknown'}'. Only HTML documents are inspected."
            )

        content_len_hdr = resp_headers.get("content-length")
        if content_len_hdr is not None:
            try:
                declared_len = int(content_len_hdr)
            except ValueError:
                declared_len = None
            if declared_len is not None and declared_len > max_bytes:
                raise FetchSecurityError(
                    f"Response Content-Length ({declared_len} bytes) exceeds {max_bytes}-byte safety cap."
                )

        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(32_768)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise FetchSecurityError(
                    f"Response body exceeded maximum allowed size ({max_bytes} bytes)."
                )
            chunks.append(chunk)

        return status, resp_headers, b"".join(chunks)
    finally:
        conn.close()


def safe_fetch_html(
    raw_url: str,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    max_redirects: int = MAX_REDIRECTS,
    max_bytes: int = MAX_HTML_BYTES,
    resolver: Callable[..., list] = socket.getaddrinfo,
) -> SafeFetchResult:
    """Safely fetch static HTML for a validated URL with strict SSRF and redirect controls."""
    val = validate_url(raw_url)
    if not val.is_valid:
        return SafeFetchResult(
            success=False,
            initial_url=raw_url,
            final_url=raw_url,
            http_status=None,
            redirect_count=0,
            had_redirect=0,
            self_redirect=0,
            content_type="",
            bytes_read=0,
            html_text=None,
            error_reason=val.error_message,
            blocked_by_security=True,
        )

    current_url = val.normalized_url
    initial_host = val.hostname
    redirect_count = 0
    all_same_host = True

    try:
        while True:
            status, headers, body = _single_hop_request(
                current_url,
                timeout=timeout,
                max_bytes=max_bytes,
                resolver=resolver,
            )

            if status in (301, 302, 303, 307, 308):
                loc = headers.get("location", "").strip()
                if not loc:
                    return SafeFetchResult(
                        success=False,
                        initial_url=val.normalized_url,
                        final_url=current_url,
                        http_status=status,
                        redirect_count=redirect_count,
                        had_redirect=int(redirect_count > 0),
                        self_redirect=0,
                        content_type="",
                        bytes_read=0,
                        html_text=None,
                        error_reason="Redirect response missing Location header.",
                    )
                redirect_count += 1
                if redirect_count > max_redirects:
                    return SafeFetchResult(
                        success=False,
                        initial_url=val.normalized_url,
                        final_url=current_url,
                        http_status=status,
                        redirect_count=redirect_count,
                        had_redirect=1,
                        self_redirect=0,
                        content_type="",
                        bytes_read=0,
                        html_text=None,
                        error_reason=f"Exceeded maximum allowed redirects ({max_redirects}).",
                        blocked_by_security=True,
                    )

                next_url = urljoin(current_url, loc)
                next_val = validate_url(next_url)
                if not next_val.is_valid:
                    raise FetchSecurityError(f"Blocked unsafe redirect target: {next_val.error_message}")
                _assert_safe_hostname_syntax(next_val.hostname)
                if next_val.hostname != initial_host:
                    all_same_host = False
                current_url = next_val.normalized_url
                continue

            if status >= 400:
                return SafeFetchResult(
                    success=False,
                    initial_url=val.normalized_url,
                    final_url=current_url,
                    http_status=status,
                    redirect_count=redirect_count,
                    had_redirect=int(redirect_count > 0),
                    self_redirect=int(redirect_count > 0 and all_same_host),
                    content_type=headers.get("content-type", ""),
                    bytes_read=len(body),
                    html_text=None,
                    error_reason=f"Target server returned HTTP status {status}.",
                )

            ctype = headers.get("content-type", "text/html").split(";")[0].strip().lower()
            html_text = body.decode("utf-8", errors="replace")
            return SafeFetchResult(
                success=True,
                initial_url=val.normalized_url,
                final_url=current_url,
                http_status=status,
                redirect_count=redirect_count,
                had_redirect=int(redirect_count > 0),
                self_redirect=int(redirect_count > 0 and all_same_host),
                content_type=ctype,
                bytes_read=len(body),
                html_text=html_text,
                error_reason="",
                blocked_by_security=False,
            )

    except FetchSecurityError as sec_exc:
        return SafeFetchResult(
            success=False,
            initial_url=val.normalized_url,
            final_url=current_url,
            http_status=None,
            redirect_count=redirect_count,
            had_redirect=int(redirect_count > 0),
            self_redirect=0,
            content_type="",
            bytes_read=0,
            html_text=None,
            error_reason=str(sec_exc),
            blocked_by_security=True,
        )
    except ssl.SSLError as ssl_exc:
        return SafeFetchResult(
            success=False,
            initial_url=val.normalized_url,
            final_url=current_url,
            http_status=None,
            redirect_count=redirect_count,
            had_redirect=int(redirect_count > 0),
            self_redirect=0,
            content_type="",
            bytes_read=0,
            html_text=None,
            error_reason=f"TLS certificate verification failed: {ssl_exc}",
            blocked_by_security=True,
        )
    except (TimeoutError, socket.timeout, OSError, http.client.HTTPException) as net_exc:
        return SafeFetchResult(
            success=False,
            initial_url=val.normalized_url,
            final_url=current_url,
            http_status=None,
            redirect_count=redirect_count,
            had_redirect=int(redirect_count > 0),
            self_redirect=0,
            content_type="",
            bytes_read=0,
            html_text=None,
            error_reason=f"Webpage retrieval failed ({type(net_exc).__name__}): {net_exc}",
            blocked_by_security=False,
        )
