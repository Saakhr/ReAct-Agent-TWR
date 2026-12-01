"""Web search tool backed by DuckDuckGo via the ``ddgs`` library."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
import time
import unicodedata
from typing import Any
from urllib.parse import SplitResult, urlsplit

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from src import config

logger = logging.getLogger(__name__)

_ALLOWED_WHITESPACE_CONTROLS = frozenset({"\t", "\n", "\r"})
_LOG_QUERY_PREVIEW_LIMIT = 80


class SearchError(Exception):
    """Base exception for Search Tool errors."""


class SearchValidationError(SearchError):
    """Raised when the search query fails input validation."""


class SearchConfigurationError(SearchError):
    """Raised when Search Tool configuration is missing or invalid."""


class SearchConnectionError(SearchError):
    """Raised when a network connection to the search service cannot be established."""


class SearchTimeoutError(SearchError):
    """Raised when the search operation times out."""


class SearchRateLimitError(SearchError):
    """Raised when the search service temporarily rate-limits requests."""


class SearchServiceError(SearchError):
    """Raised when the search service or underlying library fails."""


class SearchResponseError(SearchError):
    """Raised when the search response structure is invalid or unexpected."""


@dataclass(frozen=True)
class _SearchConfig:
    """Validated runtime configuration for the Search Tool."""

    max_results: int
    timeout: float
    max_query_length: int
    max_retries: int
    retry_delay: float
    max_retry_delay: float
    backend: str


def _get_config_value(name: str) -> Any:
    """Retrieve a required configuration attribute from ``src.config``."""
    if not hasattr(config, name):
        raise SearchConfigurationError(f"Missing required search configuration: {name}.")
    return getattr(config, name)


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate that a configuration setting is a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SearchConfigurationError(
            f"Configuration '{name}' must be a positive integer, got {value!r}."
        )
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    """Validate that a configuration setting is a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SearchConfigurationError(
            f"Configuration '{name}' must be a non-negative integer, got {value!r}."
        )
    return value


def _validate_number(value: Any, name: str, *, allow_zero: bool) -> float:
    """Validate that a configuration setting is a finite numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SearchConfigurationError(
            f"Configuration '{name}' must be a number, got {value!r}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise SearchConfigurationError(
            f"Configuration '{name}' must be a finite number, got {value!r}."
        )
    if allow_zero and numeric < 0:
        raise SearchConfigurationError(
            f"Configuration '{name}' must be >= 0, got {value!r}."
        )
    if not allow_zero and numeric <= 0:
        raise SearchConfigurationError(
            f"Configuration '{name}' must be > 0, got {value!r}."
        )
    return numeric


def _load_search_config() -> _SearchConfig:
    """Load and validate Search Tool settings from ``src.config``."""
    max_results = _validate_positive_int(
        _get_config_value("SEARCH_MAX_RESULTS"), "SEARCH_MAX_RESULTS"
    )
    timeout = _validate_number(
        _get_config_value("SEARCH_TIMEOUT"), "SEARCH_TIMEOUT", allow_zero=False
    )
    max_query_length = _validate_positive_int(
        _get_config_value("SEARCH_MAX_QUERY_LENGTH"), "SEARCH_MAX_QUERY_LENGTH"
    )
    max_retries = _validate_non_negative_int(
        _get_config_value("SEARCH_MAX_RETRIES"), "SEARCH_MAX_RETRIES"
    )
    retry_delay = _validate_number(
        _get_config_value("SEARCH_RETRY_DELAY"), "SEARCH_RETRY_DELAY", allow_zero=True
    )
    max_retry_delay = (
        _validate_number(
            getattr(config, "SEARCH_MAX_RETRY_DELAY"),
            "SEARCH_MAX_RETRY_DELAY",
            allow_zero=True,
        )
        if hasattr(config, "SEARCH_MAX_RETRY_DELAY")
        else 30.0
    )
    backend = _get_config_value("SEARCH_BACKEND")
    if not isinstance(backend, str) or not backend.strip():
        raise SearchConfigurationError(
            f"Configuration 'SEARCH_BACKEND' must be a non-empty string, got {backend!r}."
        )

    return _SearchConfig(
        max_results=max_results,
        timeout=timeout,
        max_query_length=max_query_length,
        max_retries=max_retries,
        retry_delay=retry_delay,
        max_retry_delay=max_retry_delay,
        backend=backend.strip(),
    )


def _validate_query(query: Any, max_length: int) -> str:
    """Validate and normalize the incoming search query.

    Validation policy:
    - Reject ``None`` and non-string inputs.
    - Reject null bytes and invalid control characters (Unicode category ``Cc``
      other than standard whitespace ``\\t``, ``\\n``, ``\\r``).
    - Strip leading and trailing whitespace while preserving internal spaces,
      punctuation, valid search operators, and Unicode text (including Arabic).
    - Reject empty or whitespace-only queries.
    - Reject queries exceeding ``max_length`` without truncating.
    """
    if query is None:
        raise SearchValidationError("Search query is required and cannot be None.")
    if not isinstance(query, str):
        raise SearchValidationError(
            f"Search query must be a string, got {type(query).__name__}."
        )

    for ch in query:
        if unicodedata.category(ch) == "Cc" and ch not in _ALLOWED_WHITESPACE_CONTROLS:
            raise SearchValidationError(
                "Search query contains invalid control characters."
            )

    normalized = query.strip()
    if not normalized:
        raise SearchValidationError(
            "Search query must not be empty or whitespace-only."
        )

    if len(normalized) > max_length:
        raise SearchValidationError(
            f"Search query exceeds maximum length of {max_length} characters "
            f"(got {len(normalized)})."
        )

    return normalized


def _query_preview(query: str) -> str:
    """Return a bounded preview of a query safe for log messages."""
    if len(query) <= _LOG_QUERY_PREVIEW_LIMIT:
        return query
    return f"{query[:_LOG_QUERY_PREVIEW_LIMIT]}..."


def _is_no_results_ddgs_exception(exc: DDGSException) -> bool:
    """Return True if ``ddgs`` raised its sentinel 'No results found.' exception.

    In ``ddgs`` 9.16.x, ``DDGS._search_sync`` raises ``DDGSException("No results found.")``
    when all queried engines return zero results and no underlying exception occurred.
    """
    return str(exc).strip() == "No results found." and exc.__cause__ is None


def _extract_error_text(exc: Exception) -> str:
    """Collect lowercase text from an exception and its cause chain for classification."""
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(type(current).__name__)
        parts.append(str(current))
        current = current.__cause__ or current.__context__
    return " ".join(parts).lower()


def _classify_exception(exc: Exception) -> tuple[SearchError, bool]:
    """Map an underlying search exception to ``(SearchError, is_retryable)``."""
    if isinstance(exc, SearchError):
        return exc, False

    if isinstance(exc, (TimeoutException, TimeoutError)):
        return SearchTimeoutError("Search request timed out."), True

    if isinstance(exc, RatelimitException):
        return SearchRateLimitError(
            "Search service temporarily rate-limited the request."
        ), True

    if isinstance(exc, (ConnectionError, OSError)):
        return SearchConnectionError("Unable to connect to the search service."), True

    if isinstance(exc, DDGSException):
        details = _extract_error_text(exc)

        if any(tok in details for tok in ("timeout", "timed out", "dnstimeouterror")):
            return SearchTimeoutError("Search request timed out."), True

        if any(tok in details for tok in ("ratelimit", "rate limit", "429", "too many requests")):
            return SearchRateLimitError(
                "Search service temporarily rate-limited the request."
            ), True

        if any(
            tok in details
            for tok in (
                "connecterror",
                "dnserror",
                "connection",
                "network",
                "ssl",
                "tls",
                "certificate",
                "getaddrinfo",
                "name resolution",
                "reset by peer",
                "broken pipe",
                "unreachable",
            )
        ):
            return SearchConnectionError("Unable to connect to the search service."), True

        if any(
            tok in details
            for tok in (
                "400",
                "401",
                "403",
                "404",
                "unauthorized",
                "forbidden",
                "unsupported",
                "invalid",
                "buildererror",
                "notimplemented",
                "permission",
            )
        ):
            return SearchServiceError("Search service rejected the request."), False

        if any(
            tok in details
            for tok in (
                "500",
                "502",
                "503",
                "504",
                "service unavailable",
                "temporarily unavailable",
                "temporary",
                "bad gateway",
                "gateway timeout",
                "try again",
            )
        ):
            return SearchServiceError("Search service is temporarily unavailable."), True

        return SearchServiceError("Search service failed to execute the query."), False

    return SearchServiceError("Unexpected error during search execution."), False


def _compute_retry_delay(
    base_delay: float,
    retry_attempt: int,
    exc: Exception,
    max_retry_delay: float = 30.0,
) -> float:
    """Compute bounded exponential backoff delay, honoring ``retry_after`` if provided."""
    delay = base_delay * (2 ** (retry_attempt - 1))
    retry_after = getattr(exc, "retry_after", None)
    if (
        not isinstance(retry_after, bool)
        and isinstance(retry_after, (int, float))
        and math.isfinite(float(retry_after))
        and float(retry_after) > 0
    ):
        delay = max(delay, float(retry_after))
    return min(delay, max_retry_delay)


def _execute_search(query: str, settings: _SearchConfig) -> list[Any]:
    """Run synchronous ``ddgs`` text search with bounded retries for transient errors."""
    total_attempts = 1 + settings.max_retries

    for attempt in range(1, total_attempts + 1):
        try:
            with DDGS(timeout=settings.timeout) as client:
                raw_results = client.text(
                    query,
                    max_results=settings.max_results,
                    backend=settings.backend,
                )

            if not isinstance(raw_results, list):
                raise SearchResponseError(
                    f"Expected list response from search library, got {type(raw_results).__name__}."
                )
            return raw_results

        except DDGSException as exc:
            if _is_no_results_ddgs_exception(exc):
                logger.debug("Search returned no results from ddgs.")
                return []
            mapped_error, is_retryable = _classify_exception(exc)
            original_error: Exception = exc

        except Exception as exc:
            mapped_error, is_retryable = _classify_exception(exc)
            original_error = exc

        if not is_retryable or attempt >= total_attempts:
            logger.error(
                "Search failed on attempt %d/%d: %s",
                attempt,
                total_attempts,
                mapped_error,
            )
            if mapped_error is original_error:
                raise mapped_error
            raise mapped_error from original_error

        delay = _compute_retry_delay(
            settings.retry_delay, attempt, original_error, settings.max_retry_delay
        )
        logger.warning(
            "Transient search error on attempt %d/%d (%s). Retrying in %.2fs.",
            attempt,
            total_attempts,
            mapped_error,
            delay,
        )
        if delay > 0:
            time.sleep(delay)

    raise SearchServiceError("Search failed after exhausting retries.")  # pragma: no cover


def _normalize_text_field(value: Any) -> str:
    """Normalize an optional text field to a clean single-line string."""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _extract_domain(parsed_url: SplitResult) -> str:
    """Extract normalized domain from a parsed HTTP/HTTPS URL."""
    host = (parsed_url.hostname or "").lower()
    if host.startswith("www.") and host.count(".") >= 2:
        return host[4:]
    return host


def _canonicalize_url_for_dedup(parsed_url: SplitResult) -> str:
    """Build a canonical URL key for duplicate detection while preserving query parameters."""
    scheme = parsed_url.scheme.lower()
    host = (parsed_url.hostname or "").lower()
    port = parsed_url.port

    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc = host
    elif port is not None:
        netloc = f"{host}:{port}"
    else:
        netloc = host

    path = parsed_url.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"

    query = f"?{parsed_url.query}" if parsed_url.query else ""
    return f"{scheme}://{netloc}{path}{query}"


def _parse_valid_http_url(raw_url: Any) -> tuple[str, SplitResult] | None:
    """Validate and parse an HTTP/HTTPS URL, returning ``(clean_url, parsed)`` or ``None``."""
    if not isinstance(raw_url, str):
        return None
    clean_url = raw_url.strip()
    if not clean_url:
        return None
    try:
        parsed = urlsplit(clean_url)
        _ = parsed.port
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return None

    return clean_url, parsed


def _normalize_results(raw_results: list[Any], max_results: int) -> list[dict[str, Any]]:
    """Validate, deduplicate, and normalize raw search result objects."""
    if not raw_results:
        return []

    normalized: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    mapping_count = 0

    for idx, item in enumerate(raw_results):
        if not isinstance(item, Mapping):
            logger.warning(
                "Skipping malformed search result at index %d: expected mapping, got %s.",
                idx,
                type(item).__name__,
            )
            continue

        mapping_count += 1
        raw_url = item.get("href") if "href" in item else item.get("url")
        parsed_entry = _parse_valid_http_url(raw_url)
        if parsed_entry is None:
            logger.warning("Skipping search result at index %d due to missing or invalid URL.", idx)
            continue

        original_url, parsed_url = parsed_entry
        dedup_key = _canonicalize_url_for_dedup(parsed_url)
        if dedup_key in seen_urls:
            logger.debug("Skipping duplicate search result URL at index %d.", idx)
            continue
        seen_urls.add(dedup_key)

        raw_title = item.get("title")
        if raw_title is not None and not isinstance(raw_title, str):
            logger.warning("Ignoring non-string title at index %d.", idx)
        title = _normalize_text_field(raw_title)

        raw_snippet = item.get("body") if "body" in item else item.get("snippet")
        if raw_snippet is not None and not isinstance(raw_snippet, str):
            logger.warning("Ignoring non-string snippet at index %d.", idx)
        snippet = _normalize_text_field(raw_snippet)

        source = _extract_domain(parsed_url)
        normalized.append(
            {
                "title": title,
                "url": original_url,
                "snippet": snippet,
                "position": len(normalized) + 1,
                "source": source,
            }
        )

        if len(normalized) >= max_results:
            break

    if mapping_count == 0:
        raise SearchResponseError(
            "Search response contained no valid result mappings."
        )

    return normalized


def search(query: str | None = None) -> list[dict[str, Any]]:
    """Search the web through DuckDuckGo and return normalized result metadata.

    Parameters
    ----------
    query : str
        Text search query sent by the Controller. Leading and trailing whitespace
        is stripped; Unicode text (including Arabic) and search operators are
        supported. Empty, non-string, overly long, or control-character-laden
        queries are rejected.

    Returns
    -------
    list[dict[str, Any]]
        Ordered list of search result dictionaries (up to
        ``config.SEARCH_MAX_RESULTS``, default 3). Each dictionary contains
        exactly: ``title`` (str), ``url`` (str), ``snippet`` (str),
        ``position`` (int, 1-based), and ``source`` (str, domain name).
        Returns ``[]`` only when the search succeeds with no usable results.

    Raises
    ------
    SearchConfigurationError
        If Search Tool settings in ``src.config`` are missing or invalid.
    SearchValidationError
        If ``query`` is missing, ``None``, not a string, empty/whitespace-only,
        contains invalid control characters, or exceeds ``SEARCH_MAX_QUERY_LENGTH``.
    SearchConnectionError
        If a network, DNS, or TLS connection failure occurs.
    SearchTimeoutError
        If the search request exceeds the configured timeout.
    SearchRateLimitError
        If the search service temporarily rate-limits the request.
    SearchServiceError
        If the search service or library fails unexpectedly.
    SearchResponseError
        If the response returned by ``ddgs`` has an invalid structure.

    Notes
    -----
    The maximum number of results, timeout, query length limit, retry count,
    retry delay, and backend are configured in ``src/config.py`` and can be
    adjusted without modifying this module.
    """
    settings = _load_search_config()
    validated_query = _validate_query(query, settings.max_query_length)

    logger.info(
        "Starting web search (query=%r, length=%d, max_results=%d, timeout=%.1fs, backend=%s).",
        _query_preview(validated_query),
        len(validated_query),
        settings.max_results,
        settings.timeout,
        settings.backend,
    )

    raw_results = _execute_search(validated_query, settings)
    results = _normalize_results(raw_results, settings.max_results)

    logger.info("Completed web search with %d valid result(s).", len(results))
    return results
