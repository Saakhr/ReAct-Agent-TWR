"""Unit tests for the Search Tool."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
import pytest

from src import config
from src.tools import search as search_module
from src.tools.search import (
    SearchConfigurationError,
    SearchConnectionError,
    SearchError,
    SearchRateLimitError,
    SearchResponseError,
    SearchServiceError,
    SearchTimeoutError,
    SearchValidationError,
    search,
)

_UNSET = object()


def _make_ddgs_mock(
    monkeypatch: pytest.MonkeyPatch, *, side_effect=None, return_value=_UNSET
):
    """Patch ``DDGS`` in ``src.tools.search`` and return ``(mock_cls, mock_instance)``."""
    mock_instance = MagicMock()
    if side_effect is not None:
        mock_instance.text.side_effect = side_effect
    else:
        mock_instance.text.return_value = [] if return_value is _UNSET else return_value

    mock_instance.__enter__.return_value = mock_instance
    mock_instance.__exit__.return_value = False

    mock_cls = MagicMock(return_value=mock_instance)
    monkeypatch.setattr(search_module, "DDGS", mock_cls)
    return mock_cls, mock_instance


@pytest.fixture(autouse=True)
def _default_search_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure predictable Search Tool configuration for each test."""
    monkeypatch.setattr(config, "SEARCH_MAX_RESULTS", 3)
    monkeypatch.setattr(config, "SEARCH_TIMEOUT", 10.0)
    monkeypatch.setattr(config, "SEARCH_MAX_QUERY_LENGTH", 500)
    monkeypatch.setattr(config, "SEARCH_MAX_RETRIES", 2)
    monkeypatch.setattr(config, "SEARCH_RETRY_DELAY", 0.0)
    monkeypatch.setattr(config, "SEARCH_MAX_RETRY_DELAY", 30.0)
    monkeypatch.setattr(config, "SEARCH_BACKEND", "auto")


class TestSuccessfulSearch:
    """Tests for successful search execution and configuration scaling."""

    def test_returns_three_results_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raw = [
            {"title": "Result 1", "href": "https://www.example.com/a", "body": "Snippet 1"},
            {"title": "Result 2", "href": "https://docs.python.org/3/", "body": "Snippet 2"},
            {"title": "Result 3", "href": "https://wikipedia.org/wiki/AI", "body": "Snippet 3"},
        ]
        mock_cls, mock_client = _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("AI agents")

        assert len(results) == 3
        mock_cls.assert_called_once_with(timeout=10.0)
        mock_client.text.assert_called_once_with(
            "AI agents", max_results=3, backend="auto"
        )

    def test_returns_fewer_results_when_fewer_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = [
            {"title": "Only One", "href": "https://example.org/one", "body": "Single hit"},
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("rare niche query")

        assert len(results) == 1
        assert results[0]["position"] == 1

    def test_configured_max_results_five(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config, "SEARCH_MAX_RESULTS", 5)
        raw = [
            {"title": f"R{i}", "href": f"https://example{i}.com/page", "body": f"B{i}"}
            for i in range(1, 6)
        ]
        _, mock_client = _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("python")

        assert len(results) == 5
        assert [r["position"] for r in results] == [1, 2, 3, 4, 5]
        mock_client.text.assert_called_once_with(
            "python", max_results=5, backend="auto"
        )

    def test_configured_max_results_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config, "SEARCH_MAX_RESULTS", 1)
        raw = [
            {"title": "First", "href": "https://first.example.com", "body": "First body"},
            {"title": "Second", "href": "https://second.example.com", "body": "Second body"},
        ]
        _, mock_client = _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("single result")

        assert len(results) == 1
        assert results[0]["title"] == "First"
        mock_client.text.assert_called_once_with(
            "single result", max_results=1, backend="auto"
        )

    def test_result_schema_exact_keys_positions_order_and_domain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = [
            {
                "title": "  Intro to   AI  ",
                "href": "https://www.Example.COM/article/123?ref=nav",
                "body": "  Learn   about AI. ",
                "extra_provider_field": "should_not_leak",
            },
            {
                "title": "Python Docs",
                "href": "https://docs.python.org:443/3/library/urllib.parse.html",
                "body": "URL parsing module",
            },
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("  Intro   AI  ")

        assert len(results) == 2
        for result in results:
            assert set(result.keys()) == {"title", "url", "snippet", "position", "source"}

        assert results[0] == {
            "title": "Intro to AI",
            "url": "https://www.Example.COM/article/123?ref=nav",
            "snippet": "Learn about AI.",
            "position": 1,
            "source": "example.com",
        }
        assert results[1] == {
            "title": "Python Docs",
            "url": "https://docs.python.org:443/3/library/urllib.parse.html",
            "snippet": "URL parsing module",
            "position": 2,
            "source": "docs.python.org",
        }


class TestQueryValidation:
    """Tests for query validation rules."""

    def test_missing_query_raises_validation_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_cls, _ = _make_ddgs_mock(monkeypatch)

        with pytest.raises(SearchValidationError):
            search()

        mock_cls.assert_not_called()

    @pytest.mark.parametrize(
        "bad_query",
        [
            None,
            123,
            ["AI", "agents"],
            {"query": "AI"},
            "",
            "   ",
            "\n\t  \r",
            "hello\x00world",
            "bad\x07bell",
            "ansi\x1b[31m",
        ],
    )
    def test_invalid_queries_raise_validation_error_without_calling_ddgs(
        self, monkeypatch: pytest.MonkeyPatch, bad_query
    ) -> None:
        mock_cls, _ = _make_ddgs_mock(monkeypatch)

        with pytest.raises(SearchValidationError):
            search(bad_query)

        mock_cls.assert_not_called()

    def test_query_exceeding_max_length_is_rejected_not_truncated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "SEARCH_MAX_QUERY_LENGTH", 20)
        mock_cls, _ = _make_ddgs_mock(monkeypatch)

        with pytest.raises(SearchValidationError):
            search("a" * 21)

        mock_cls.assert_not_called()

    def test_unicode_arabic_and_operators_preserved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = [
            {
                "title": "الذكاء الاصطناعي",
                "href": "https://ar.wikipedia.org/wiki/AI",
                "body": "مقالة",
            }
        ]
        _, mock_client = _make_ddgs_mock(monkeypatch, return_value=raw)

        query = '  "الذكاء الاصطناعي"   site:wikipedia.org -spam  '
        results = search(query)

        assert len(results) == 1
        mock_client.text.assert_called_once_with(
            '"الذكاء الاصطناعي"   site:wikipedia.org -spam',
            max_results=3,
            backend="auto",
        )


class TestConfigurationValidation:
    """Tests for configuration validation errors."""

    @pytest.mark.parametrize(
        ("setting", "bad_value"),
        [
            ("SEARCH_MAX_RESULTS", 0),
            ("SEARCH_MAX_RESULTS", -2),
            ("SEARCH_MAX_RESULTS", "3"),
            ("SEARCH_MAX_RESULTS", True),
            ("SEARCH_MAX_RESULTS", None),
            ("SEARCH_TIMEOUT", 0),
            ("SEARCH_TIMEOUT", -5),
            ("SEARCH_TIMEOUT", "10"),
            ("SEARCH_TIMEOUT", float("nan")),
            ("SEARCH_TIMEOUT", float("inf")),
            ("SEARCH_MAX_QUERY_LENGTH", 0),
            ("SEARCH_MAX_RETRIES", -1),
            ("SEARCH_MAX_RETRIES", False),
            ("SEARCH_RETRY_DELAY", -0.5),
            ("SEARCH_BACKEND", ""),
            ("SEARCH_BACKEND", 123),
        ],
    )
    def test_invalid_config_raises_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch, setting: str, bad_value
    ) -> None:
        monkeypatch.setattr(config, setting, bad_value)
        mock_cls, _ = _make_ddgs_mock(monkeypatch)

        with pytest.raises(SearchConfigurationError):
            search("valid query")

        mock_cls.assert_not_called()

    def test_missing_config_raises_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delattr(config, "SEARCH_MAX_RESULTS")
        mock_cls, _ = _make_ddgs_mock(monkeypatch)

        with pytest.raises(SearchConfigurationError):
            search("valid query")

        mock_cls.assert_not_called()


class TestResponseProcessing:
    """Tests for response parsing, normalization, and deduplication."""

    def test_empty_result_collection_returns_empty_list(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_ddgs_mock(monkeypatch, return_value=[])

        assert search("nothing matches") == []

    def test_ddgs_no_results_sentinel_exception_returns_empty_list(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_ddgs_mock(monkeypatch, side_effect=DDGSException("No results found."))

        assert search("nothing matches") == []

    def test_missing_title_normalized_to_empty_string(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = [{"href": "https://example.com/no-title", "body": "Some snippet"}]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("query")

        assert len(results) == 1
        assert results[0]["title"] == ""
        assert results[0]["url"] == "https://example.com/no-title"

    def test_missing_url_skips_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raw = [
            {"title": "Missing URL", "body": "No href"},
            {"title": "Valid", "href": "https://example.org/ok", "body": "Ok"},
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("query")

        assert len(results) == 1
        assert results[0]["url"] == "https://example.org/ok"
        assert results[0]["position"] == 1

    def test_missing_snippet_normalized_to_empty_string(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = [{"title": "Title Only", "href": "https://example.com/page"}]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("query")

        assert len(results) == 1
        assert results[0]["snippet"] == ""

    def test_invalid_urls_are_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        raw = [
            {"title": "JS", "href": "javascript:alert(1)", "body": "bad"},
            {"title": "FTP", "href": "ftp://example.com/file", "body": "bad"},
            {"title": "Relative", "href": "/relative/path", "body": "bad"},
            {"title": "Empty", "href": "   ", "body": "bad"},
            {"title": "Bad Port Alpha", "href": "http://example.com:abc/", "body": "bad"},
            {"title": "Bad Port Range", "href": "http://example.com:99999/", "body": "bad"},
            {"title": "Valid", "href": "http://example.net/good", "body": "good"},
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("query")

        assert len(results) == 1
        assert results[0]["url"] == "http://example.net/good"
        assert results[0]["source"] == "example.net"

    def test_duplicate_urls_deduplicated_preserving_query_params_and_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = [
            {"title": "First", "href": "https://example.com/article?id=1", "body": "A"},
            {"title": "Dup Fragment", "href": "https://EXAMPLE.com/article/?id=1#sec", "body": "B"},
            {"title": "Diff Param", "href": "https://example.com/article?id=2", "body": "C"},
            {"title": "Third", "href": "https://example.org/", "body": "D"},
            {"title": "Dup Root", "href": "https://example.org", "body": "E"},
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("query")

        assert [r["url"] for r in results] == [
            "https://example.com/article?id=1",
            "https://example.com/article?id=2",
            "https://example.org/",
        ]
        assert [r["position"] for r in results] == [1, 2, 3]

    @pytest.mark.parametrize("bad_response", [None, "not a list", {"title": "dict"}, 42])
    def test_malformed_top_level_response_raises_response_error(
        self, monkeypatch: pytest.MonkeyPatch, bad_response
    ) -> None:
        _make_ddgs_mock(monkeypatch, return_value=bad_response)

        with pytest.raises(SearchResponseError):
            search("query")

    def test_all_non_mapping_items_raises_response_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_ddgs_mock(monkeypatch, return_value=["bad-item", 123])

        with pytest.raises(SearchResponseError):
            search("query")

    def test_more_results_than_configured_are_capped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "SEARCH_MAX_RESULTS", 2)
        raw = [
            {"title": f"T{i}", "href": f"https://example{i}.com", "body": f"B{i}"}
            for i in range(1, 6)
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("query")

        assert len(results) == 2
        assert [r["position"] for r in results] == [1, 2]

    def test_mixture_of_valid_and_invalid_results(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = [
            "not-a-dict",
            {"title": "Bad URL", "href": "mailto:test@example.com", "body": "skip"},
            {"title": 123, "href": "https://valid1.example.com", "body": None},
            {"title": "Valid 2", "href": "https://valid2.example.com/path", "body": "Snippet 2"},
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        results = search("query")

        assert len(results) == 2
        assert results[0] == {
            "title": "",
            "url": "https://valid1.example.com",
            "snippet": "",
            "position": 1,
            "source": "valid1.example.com",
        }
        assert results[1]["position"] == 2
        assert results[1]["title"] == "Valid 2"


class TestFailuresAndRetries:
    """Tests for error mapping and bounded retry behavior."""

    def test_connection_failure_raises_search_connection_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, mock_client = _make_ddgs_mock(
            monkeypatch,
            side_effect=DDGSException("ConnectError: failed to resolve host"),
        )

        with pytest.raises(SearchConnectionError) as exc_info:
            search("query")

        assert isinstance(exc_info.value, SearchError)
        assert exc_info.value.__cause__ is not None
        assert mock_client.text.call_count == 3  # 1 initial + 2 retries

    def test_timeout_raises_search_timeout_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, mock_client = _make_ddgs_mock(
            monkeypatch, side_effect=TimeoutException("Request timed out")
        )

        with pytest.raises(SearchTimeoutError):
            search("query")

        assert mock_client.text.call_count == 3

    def test_rate_limit_raises_search_rate_limit_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, mock_client = _make_ddgs_mock(
            monkeypatch, side_effect=RatelimitException("429 Too Many Requests")
        )

        with pytest.raises(SearchRateLimitError):
            search("query")

        assert mock_client.text.call_count == 3

    def test_temporary_service_failure_exhausts_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, mock_client = _make_ddgs_mock(
            monkeypatch,
            side_effect=DDGSException("503 Service Unavailable"),
        )

        with pytest.raises(SearchServiceError):
            search("query")

        assert mock_client.text.call_count == 3

    def test_unexpected_library_exception_not_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, mock_client = _make_ddgs_mock(
            monkeypatch, side_effect=RuntimeError("unexpected internal bug")
        )

        with pytest.raises(SearchServiceError) as exc_info:
            search("query")

        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert mock_client.text.call_count == 1

    def test_permanent_service_error_does_not_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, mock_client = _make_ddgs_mock(
            monkeypatch, side_effect=DDGSException("403 Forbidden")
        )

        with pytest.raises(SearchServiceError):
            search("query")

        assert mock_client.text.call_count == 1

    def test_retry_succeeds_after_temporary_failure_with_backoff(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "SEARCH_RETRY_DELAY", 1.0)
        sleep_calls: list[float] = []
        monkeypatch.setattr(search_module.time, "sleep", sleep_calls.append)

        valid_response = [
            {"title": "Recovered", "href": "https://example.com/ok", "body": "Success"}
        ]
        _, mock_client = _make_ddgs_mock(
            monkeypatch,
            side_effect=[
                TimeoutException("timed out"),
                DDGSException("ConnectError: reset"),
                valid_response,
            ],
        )

        results = search("retry query")

        assert len(results) == 1
        assert results[0]["title"] == "Recovered"
        assert mock_client.text.call_count == 3
        assert sleep_calls == [1.0, 2.0]

    def test_retry_after_honored_when_exposed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "SEARCH_MAX_RETRIES", 1)
        monkeypatch.setattr(config, "SEARCH_RETRY_DELAY", 1.0)
        sleep_calls: list[float] = []
        monkeypatch.setattr(search_module.time, "sleep", sleep_calls.append)

        rate_exc = RatelimitException("429 Too Many Requests")
        rate_exc.retry_after = 5  # type: ignore[attr-defined]
        valid_response = [
            {"title": "OK", "href": "https://example.com", "body": "Done"}
        ]
        _make_ddgs_mock(monkeypatch, side_effect=[rate_exc, valid_response])

        results = search("rate limited")

        assert len(results) == 1
        assert sleep_calls == [5.0]

    def test_retry_after_clamped_to_max_retry_delay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "SEARCH_MAX_RETRIES", 1)
        monkeypatch.setattr(config, "SEARCH_RETRY_DELAY", 1.0)
        monkeypatch.setattr(config, "SEARCH_MAX_RETRY_DELAY", 12.0)
        sleep_calls: list[float] = []
        monkeypatch.setattr(search_module.time, "sleep", sleep_calls.append)

        rate_exc = RatelimitException("429 Too Many Requests")
        rate_exc.retry_after = 3600  # type: ignore[attr-defined]
        valid_response = [
            {"title": "OK", "href": "https://example.com", "body": "Done"}
        ]
        _make_ddgs_mock(monkeypatch, side_effect=[rate_exc, valid_response])

        results = search("rate limited clamped")

        assert len(results) == 1
        assert sleep_calls == [12.0]


class TestLogging:
    """Tests for Search Tool structured logging."""

    def test_logs_start_completion_and_warnings(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        raw = [
            {"title": "Bad URL", "href": "javascript:void(0)", "body": "skip"},
            {"title": "Valid", "href": "https://example.com/a", "body": "ok"},
        ]
        _make_ddgs_mock(monkeypatch, return_value=raw)

        with caplog.at_level(logging.INFO, logger="src.tools.search"):
            results = search("ai agents")

        assert len(results) == 1
        messages = [record.getMessage() for record in caplog.records]
        assert any("Starting web search" in msg for msg in messages)
        assert any("Skipping search result" in msg for msg in messages)
        assert any("Completed web search with 1 valid result(s)" in msg for msg in messages)
