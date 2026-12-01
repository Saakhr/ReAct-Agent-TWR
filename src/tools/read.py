"""Web page reader tool with URL validation, SSRF protection, and HTML extraction."""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import logging
import math
import re
import socket
import time
import unicodedata
from typing import Any
from urllib.parse import SplitResult, urljoin, urlsplit

from bs4 import BeautifulSoup, Tag
import requests

from src import config

logger = logging.getLogger(__name__)

_SUPPORTED_HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_SUPPORTED_TEXT_TYPES = frozenset({"text/plain"})
_LOCAL_HOSTNAMES = frozenset({"localhost", "localhost.localdomain"})
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal")
_METADATA_NETWORK_V4 = ipaddress.ip_network("169.254.0.0/16")
_ALWAYS_REMOVE_TAGS = ("script", "style", "noscript", "svg", "iframe", "nav", "aside", "form")
_NOISE_PATTERNS = re.compile(
    r"(?:^|[-_\s])(ad|ads|advert|advertisement|banner|cookie|consent|popup|modal|sidebar|menu|nav|social|share)(?:$|[-_\s])",
    re.IGNORECASE,
)
_CONTENT_SELECTORS = (
    "[role='main']",
    "#content",
    ".content",
    "#main",
    ".post-content",
    ".article-content",
    ".entry-content",
)
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_MAX_RETRIES = 1
_RETRY_DELAY = 0.5


class ReadError(Exception):
    """Base exception for Read Tool errors."""


class ReadConfigurationError(ReadError):
    """Raised when Read Tool configuration in ``src.config`` is missing or invalid."""


class ReadValidationError(ReadError):
    """Raised when the input URL fails validation."""


class ReadSecurityError(ReadError):
    """Raised when a URL or redirect target violates SSRF security rules."""


class ReadConnectionError(ReadError):
    """Raised when DNS resolution, TLS, or network connection fails."""


class ReadTimeoutError(ReadError):
    """Raised when an HTTP connection or read times out."""


class ReadHTTPError(ReadError):
    """Raised when the server returns an HTTP error status."""


class ReadResponseError(ReadError):
    """Raised when the HTTP response headers, type, encoding, or size are invalid."""


class ReadExtractionError(ReadError):
    """Raised when page content cannot be parsed or extracted."""


@dataclass(frozen=True)
class _ReadConfig:
    """Validated runtime configuration for the Read Tool."""

    timeout: float
    max_content_length: int
    max_response_bytes: int
    max_redirects: int
    max_url_length: int
    allowed_ports: tuple[int, ...]
    user_agent: str


def _get_config_value(name: str) -> Any:
    if not hasattr(config, name):
        raise ReadConfigurationError(f"Missing required read configuration: {name}.")
    return getattr(config, name)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ReadConfigurationError(
            f"Configuration '{name}' must be a positive integer, got {value!r}."
        )
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReadConfigurationError(
            f"Configuration '{name}' must be a non-negative integer, got {value!r}."
        )
    return value


def _validate_positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReadConfigurationError(
            f"Configuration '{name}' must be a positive number, got {value!r}."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ReadConfigurationError(
            f"Configuration '{name}' must be a finite number > 0, got {value!r}."
        )
    return numeric


def _load_read_config() -> _ReadConfig:
    """Load and validate Read Tool settings from ``src.config``."""
    timeout = _validate_positive_number(_get_config_value("READ_TIMEOUT"), "READ_TIMEOUT")
    max_content_length = _validate_positive_int(
        _get_config_value("READ_MAX_CONTENT_LENGTH"), "READ_MAX_CONTENT_LENGTH"
    )
    max_response_bytes = _validate_positive_int(
        _get_config_value("READ_MAX_RESPONSE_BYTES"), "READ_MAX_RESPONSE_BYTES"
    )
    max_redirects = _validate_non_negative_int(
        _get_config_value("READ_MAX_REDIRECTS"), "READ_MAX_REDIRECTS"
    )
    max_url_length = _validate_positive_int(
        _get_config_value("READ_MAX_URL_LENGTH"), "READ_MAX_URL_LENGTH"
    )

    raw_ports = _get_config_value("READ_ALLOWED_PORTS")
    if not isinstance(raw_ports, (tuple, list)) or not raw_ports:
        raise ReadConfigurationError(
            "Configuration 'READ_ALLOWED_PORTS' must be a non-empty tuple or list of ports."
        )
    ports: list[int] = []
    for port in raw_ports:
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            raise ReadConfigurationError(
                f"Invalid port {port!r} in 'READ_ALLOWED_PORTS'."
            )
        ports.append(port)

    user_agent = _get_config_value("READ_USER_AGENT")
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise ReadConfigurationError(
            f"Configuration 'READ_USER_AGENT' must be a non-empty string, got {user_agent!r}."
        )

    return _ReadConfig(
        timeout=timeout,
        max_content_length=max_content_length,
        max_response_bytes=max_response_bytes,
        max_redirects=max_redirects,
        max_url_length=max_url_length,
        allowed_ports=tuple(ports),
        user_agent=user_agent.strip(),
    )


def _validate_url(
    raw_url: Any,
    max_url_length: int,
    allowed_ports: tuple[int, ...],
) -> tuple[str, SplitResult, str, int]:
    """Validate URL syntax, scheme, credentials, port, and hostname."""
    if raw_url is None:
        raise ReadValidationError("URL is required and cannot be None.")
    if not isinstance(raw_url, str):
        raise ReadValidationError(f"URL must be a string, got {type(raw_url).__name__}.")

    for ch in raw_url:
        if unicodedata.category(ch) == "Cc":
            raise ReadValidationError("URL contains invalid control characters.")

    clean_url = raw_url.strip()
    if not clean_url:
        raise ReadValidationError("URL must not be empty or whitespace-only.")

    if len(clean_url) > max_url_length:
        raise ReadValidationError(
            f"URL exceeds maximum length of {max_url_length} characters."
        )

    try:
        parsed = urlsplit(clean_url)
    except ValueError as exc:
        raise ReadValidationError("URL is malformed.") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ReadValidationError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only http and https are allowed."
        )

    if parsed.username is not None or parsed.password is not None:
        raise ReadValidationError("URLs containing embedded credentials are not allowed.")

    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        raise ReadValidationError("URL must include a valid hostname.")

    try:
        hostname.encode("idna")
    except UnicodeError as exc:
        raise ReadValidationError("URL hostname contains invalid Unicode characters.") from exc

    try:
        port = parsed.port
    except ValueError as exc:
        raise ReadValidationError("URL contains an invalid port.") from exc

    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    if effective_port not in allowed_ports:
        raise ReadValidationError(
            f"Port {effective_port} is not allowed. Permitted ports: {allowed_ports}."
        )

    return clean_url, parsed, hostname, effective_port


def _is_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if ``ip_obj`` is a globally routable public IP address."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _METADATA_NETWORK_V4:
        return False

    return bool(
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


def _validate_public_destination(hostname: str, port: int) -> None:
    """Resolve ``hostname`` and reject any local, private, or non-public IP address."""
    if hostname in _LOCAL_HOSTNAMES or hostname.endswith(_LOCAL_SUFFIXES):
        raise ReadSecurityError("Access to local or internal hostnames is prohibited.")

    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise ReadSecurityError(
                "Access to private, loopback, link-local, or reserved IP addresses is prohibited."
            )
        return

    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ReadConnectionError("Unable to resolve destination hostname.") from exc
    except OSError as exc:
        raise ReadConnectionError("Network error while resolving destination hostname.") from exc

    if not addr_infos:
        raise ReadConnectionError("Destination hostname resolved to no addresses.")

    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = sockaddr[0].split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise ReadSecurityError("Destination resolved to an invalid IP address.") from exc

        if not _is_public_ip(resolved_ip):
            raise ReadSecurityError(
                "Destination resolves to a non-public or restricted network address."
            )


def _send_single_request(
    session: requests.Session,
    url: str,
    settings: _ReadConfig,
) -> requests.Response:
    """Execute one HTTP GET request with bounded retries for transient network errors."""
    headers = {"User-Agent": settings.user_agent}
    total_attempts = 1 + _MAX_RETRIES

    for attempt in range(1, total_attempts + 1):
        try:
            response = session.get(
                url,
                headers=headers,
                timeout=(settings.timeout, settings.timeout),
                allow_redirects=False,
                verify=True,
                stream=True,
            )
        except (requests.exceptions.ConnectTimeout, requests.exceptions.ReadTimeout, requests.exceptions.Timeout) as exc:
            if attempt >= total_attempts:
                raise ReadTimeoutError("HTTP request timed out while reading the page.") from exc
            time.sleep(_RETRY_DELAY * attempt)
            continue
        except requests.exceptions.SSLError as exc:
            raise ReadConnectionError("TLS/SSL certificate verification failed.") from exc
        except requests.exceptions.ConnectionError as exc:
            if attempt >= total_attempts:
                raise ReadConnectionError("Unable to connect to the target server.") from exc
            time.sleep(_RETRY_DELAY * attempt)
            continue
        except requests.exceptions.TooManyRedirects as exc:
            raise ReadHTTPError("Too many HTTP redirects.") from exc
        except requests.exceptions.RequestException as exc:
            raise ReadHTTPError("HTTP request failed.") from exc

        if response.status_code in _RETRYABLE_STATUS_CODES and attempt < total_attempts:
            response.close()
            time.sleep(_RETRY_DELAY * attempt)
            continue

        return response

    raise ReadConnectionError("Failed to fetch URL after retries.")  # pragma: no cover


def _fetch_with_safe_redirects(
    initial_url: str,
    initial_hostname: str,
    initial_port: int,
    settings: _ReadConfig,
) -> tuple[requests.Response, str]:
    """Fetch ``initial_url`` while validating every redirect target against SSRF rules."""
    current_url = initial_url
    current_hostname = initial_hostname
    current_port = initial_port

    _validate_public_destination(current_hostname, current_port)

    with requests.Session() as session:
        for redirect_count in range(settings.max_redirects + 1):
            if redirect_count > 0:
                _validate_public_destination(current_hostname, current_port)
            response = _send_single_request(session, current_url, settings)

            if 300 <= response.status_code < 400:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise ReadHTTPError(
                        f"Redirect response ({response.status_code}) missing Location header."
                    )
                if redirect_count >= settings.max_redirects:
                    raise ReadHTTPError(
                        f"Exceeded maximum redirect limit ({settings.max_redirects})."
                    )
                next_raw = urljoin(current_url, location.strip())
                current_url, _, current_hostname, current_port = _validate_url(
                    next_raw, settings.max_url_length, settings.allowed_ports
                )
                logger.debug("Following validated redirect %d to %s.", redirect_count + 1, current_url)
                continue

            return response, current_url

    raise ReadHTTPError(f"Exceeded maximum redirect limit ({settings.max_redirects}).")


def _extract_content_type(response: requests.Response) -> str:
    """Return normalized MIME type from ``Content-Type`` header."""
    raw_ct = response.headers.get("Content-Type")
    if not isinstance(raw_ct, str) or not raw_ct.strip():
        raise ReadResponseError("Response is missing a Content-Type header.")
    return raw_ct.split(";", 1)[0].strip().lower()


def _read_bounded_body(response: requests.Response, max_bytes: int) -> bytes:
    """Read response body via streaming while enforcing ``max_bytes``."""
    raw_length = response.headers.get("Content-Length")
    if isinstance(raw_length, str) and raw_length.strip().isdigit():
        if int(raw_length.strip()) > max_bytes:
            raise ReadResponseError(
                f"Response Content-Length exceeds maximum allowed size ({max_bytes} bytes)."
            )

    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=16384):
        if not chunk:
            continue
        if not isinstance(chunk, bytes):
            raise ReadResponseError("Received non-bytes chunk from HTTP response.")
        total += len(chunk)
        if total > max_bytes:
            raise ReadResponseError(
                f"Response body exceeded maximum allowed size ({max_bytes} bytes)."
            )
        chunks.append(chunk)

    body = b"".join(chunks)
    if not body.strip():
        raise ReadResponseError("Response body is empty.")
    return body


def _extract_declared_charset(response: requests.Response) -> str | None:
    """Return explicit ``charset`` parameter from ``Content-Type``, or ``None``."""
    raw_ct = response.headers.get("Content-Type", "")
    if not isinstance(raw_ct, str) or ";" not in raw_ct:
        return None
    for part in raw_ct.split(";")[1:]:
        key, sep, value = part.partition("=")
        if sep and key.strip().lower() == "charset":
            charset = value.strip().strip("\"'")
            if charset:
                return charset
    return None


def _decode_body(body: bytes, response: requests.Response) -> str:
    """Decode response bytes into a Unicode string without re-reading ``response.content``."""
    declared_charset = _extract_declared_charset(response)
    raw_candidates: list[str] = []
    if declared_charset is not None:
        raw_candidates.append(declared_charset)
    else:
        raw_candidates.append("utf-8")

    try:
        from charset_normalizer import from_bytes

        best = from_bytes(body).best()
        if best is not None and best.encoding:
            raw_candidates.append(best.encoding)
    except ImportError:
        pass

    if isinstance(response.encoding, str) and response.encoding.strip():
        raw_candidates.append(response.encoding.strip())

    raw_candidates.extend(["utf-8", "latin-1"])

    seen: set[str] = set()
    for enc in raw_candidates:
        key = enc.lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            return body.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue

    raise ReadResponseError("Unable to decode response body with a supported text encoding.")


def _validate_and_read_response(
    response: requests.Response,
    settings: _ReadConfig,
) -> tuple[str, str]:
    """Validate HTTP status, headers, size, and decode the body as text."""
    try:
        if response.status_code == 429:
            raise ReadHTTPError("Target server rate-limited the request (HTTP 429).")
        if response.status_code >= 400:
            raise ReadHTTPError(f"HTTP request failed with status {response.status_code}.")

        mime_type = _extract_content_type(response)
        if mime_type not in _SUPPORTED_HTML_TYPES and mime_type not in _SUPPORTED_TEXT_TYPES:
            raise ReadResponseError(
                f"Unsupported Content-Type '{mime_type}'. Only HTML and plain text are supported."
            )

        body = _read_bounded_body(response, settings.max_response_bytes)
        text = _decode_body(body, response)
        return mime_type, text
    finally:
        response.close()


def _is_noise_element(tag: Tag) -> bool:
    """Return True if a tag's class or id clearly indicates ads/cookies/navigation noise."""
    attrs = tag.attrs or {}
    tokens: list[str] = []
    tag_id = attrs.get("id")
    if isinstance(tag_id, str):
        tokens.append(tag_id)
    classes = attrs.get("class")
    if isinstance(classes, list):
        tokens.extend(str(c) for c in classes)
    elif isinstance(classes, str):
        tokens.append(classes)
    combined = " ".join(tokens)
    return bool(combined and _NOISE_PATTERNS.search(combined))


def _select_main_container(soup: BeautifulSoup) -> Tag:
    """Pick the most meaningful content container in priority order."""
    for tag_name in ("article", "main"):
        found = soup.find(tag_name)
        if isinstance(found, Tag) and found.get_text(strip=True):
            return found

    for selector in _CONTENT_SELECTORS:
        found = soup.select_one(selector)
        if isinstance(found, Tag) and found.get_text(strip=True):
            return found

    if isinstance(soup.body, Tag):
        return soup.body
    return soup


def _clean_text(raw_text: str) -> str:
    """Normalize whitespace and newlines while preserving paragraphs and Unicode/Arabic."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    cleaned_lines: list[str] = []
    blank_streak = 0

    for line in normalized.split("\n"):
        collapsed = re.sub(r" {2,}", " ", line).strip()
        if not collapsed:
            blank_streak += 1
            if cleaned_lines and blank_streak == 1:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(collapsed)

    return "\n".join(cleaned_lines).strip()


def _extract_html_content(html: str) -> tuple[str, str]:
    """Extract cleaned page title and main textual content from HTML."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title is not None:
        title = _clean_text(soup.title.get_text())

    container = _select_main_container(soup)

    for tag in list(container.find_all(_ALWAYS_REMOVE_TAGS)):
        tag.decompose()

    # Remove top-level header/footer only when not inside an article container
    if container.name != "article":
        for tag in list(container.find_all(("header", "footer"))):
            if tag.find_parent("article") is None:
                tag.decompose()

    for tag in list(container.find_all(True)):
        if isinstance(tag, Tag) and tag.attrs is not None and _is_noise_element(tag):
            # Avoid deleting the container itself if it matched a broad class name
            if tag is not container:
                tag.decompose()

    raw_text = container.get_text(separator="\n")
    return title, _clean_text(raw_text)


def _truncate_text(text: str, max_length: int) -> tuple[str, bool]:
    """Truncate ``text`` to at most ``max_length`` chars, preferring word boundaries."""
    if len(text) <= max_length:
        return text, False

    candidate = text[:max_length]
    if text[max_length].isspace():
        return candidate.rstrip(), True

    boundary = max(candidate.rfind(" "), candidate.rfind("\n"))
    if boundary > 0:
        return candidate[:boundary].rstrip(), True

    return candidate.rstrip(), True


def read(url: str | None = None) -> dict[str, Any]:
    """Fetch a public web page URL, extract clean text, and return structured metadata.

    Parameters
    ----------
    url : str
        HTTP or HTTPS URL of a public web page.

    Returns
    -------
    dict[str, Any]
        Structured result dictionary with keys:
        ``success`` (bool), ``url`` (str), ``final_url`` (str),
        ``title`` (str), ``content`` (str), ``truncated`` (bool),
        and ``error`` (str | None).
    """
    original_url_str = url.strip() if isinstance(url, str) else ""
    final_url = original_url_str

    try:
        settings = _load_read_config()
        clean_url, _, hostname, port = _validate_url(
            url, settings.max_url_length, settings.allowed_ports
        )
        original_url_str = clean_url
        final_url = clean_url

        logger.info("Starting web read (url=%s).", clean_url)

        response, final_url = _fetch_with_safe_redirects(
            clean_url, hostname, port, settings
        )
        mime_type, raw_text = _validate_and_read_response(response, settings)

        if mime_type in _SUPPORTED_TEXT_TYPES:
            title = ""
            extracted = _clean_text(raw_text)
        else:
            title, extracted = _extract_html_content(raw_text)

        content, truncated = _truncate_text(extracted, settings.max_content_length)

        logger.info(
            "Completed web read (final_url=%s, chars=%d, truncated=%s).",
            final_url,
            len(content),
            truncated,
        )
        return {
            "success": True,
            "url": original_url_str,
            "final_url": final_url,
            "title": title,
            "content": content,
            "truncated": truncated,
            "error": None,
        }

    except ReadError as exc:
        logger.warning("Web read failed (url=%s): %s", original_url_str or "<invalid>", exc)
        return {
            "success": False,
            "url": original_url_str,
            "final_url": final_url,
            "title": "",
            "content": "",
            "truncated": False,
            "error": str(exc),
        }
