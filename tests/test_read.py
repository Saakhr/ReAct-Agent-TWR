"""Unit and integration tests for the Web Read Tool."""

from __future__ import annotations

import json
from pathlib import Path
import socket
from unittest.mock import MagicMock

import pytest
import requests

from src import config
from src.agent import react
from src.tools import read as read_module
from src.tools import search as search_module
from src.tools.read import read
from src.tools.registry import create_default_registry


def _mock_public_dns(monkeypatch: pytest.MonkeyPatch, ip: str = "93.184.216.34") -> None:
    """Mock ``socket.getaddrinfo`` to resolve to a public IP address."""

    def _fake_getaddrinfo(host, port, *args, **kwargs):
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (ip, port or 80))]

    monkeypatch.setattr(read_module.socket, "getaddrinfo", _fake_getaddrinfo)


def _make_response(
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    body: bytes = b"<html><head><title>Test</title></head><body><p>Hello world</p></body></html>",
    encoding: str | None = "utf-8",
    chunks: list[Any] | None = None,
) -> MagicMock:
    """Create a mock ``requests.Response`` object."""
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.headers = headers if headers is not None else {"Content-Type": "text/html; charset=utf-8"}
    resp.encoding = encoding
    resp.apparent_encoding = encoding

    if chunks is not None:
        resp.iter_content.return_value = iter(chunks)
    else:
        resp.iter_content.return_value = iter([body] if body else [])
    return resp


def _mock_session(monkeypatch: pytest.MonkeyPatch, *, side_effect=None, responses=None):
    """Patch ``requests.Session`` in ``src.tools.read``."""
    session = MagicMock()
    session.__enter__.return_value = session
    session.__exit__.return_value = False
    if side_effect is not None:
        session.get.side_effect = side_effect
    elif responses is not None:
        if isinstance(responses, list):
            session.get.side_effect = responses
        else:
            session.get.return_value = responses
    else:
        session.get.return_value = _make_response()

    session_cls = MagicMock(return_value=session)
    monkeypatch.setattr(read_module.requests, "Session", session_cls)
    return session_cls, session


@pytest.fixture(autouse=True)
def _default_read_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Read Tool configuration deterministic across tests."""
    monkeypatch.setattr(config, "READ_TIMEOUT", 10.0)
    monkeypatch.setattr(config, "READ_MAX_CONTENT_LENGTH", 3000)
    monkeypatch.setattr(config, "READ_MAX_RESPONSE_BYTES", 2_000_000)
    monkeypatch.setattr(config, "READ_MAX_REDIRECTS", 5)
    monkeypatch.setattr(config, "READ_MAX_URL_LENGTH", 2048)
    monkeypatch.setattr(config, "READ_ALLOWED_PORTS", (80, 443))
    monkeypatch.setattr(config, "READ_USER_AGENT", "ReAct-Agent-TWR/1.0")
    monkeypatch.setattr(read_module.time, "sleep", lambda _: None)


class TestInputValidation:
    """A. Input validation tests."""

    @pytest.mark.parametrize("scheme", ["http", "https"])
    def test_valid_http_and_https_urls_succeed(
        self, monkeypatch: pytest.MonkeyPatch, scheme: str
    ) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(monkeypatch, responses=_make_response())

        result = read(f"{scheme}://example.com/article")

        assert result["success"] is True
        assert result["url"] == f"{scheme}://example.com/article"
        assert result["error"] is None

    @pytest.mark.parametrize(
        "bad_url",
        [
            None,
            "",
            "   ",
            123,
            "not-a-url",
            "https:///missing-host",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "data:text/html,<h1>Hi</h1>",
            "https://example.com:8080/page",
            "https://example.com:99999/page",
            "https://user:secret@example.com/page",
            "https://example.com/\x00bad",
            "https://example.com/\nline",
        ],
    )
    def test_invalid_urls_rejected_without_http_call(
        self, monkeypatch: pytest.MonkeyPatch, bad_url
    ) -> None:
        session_cls, _ = _mock_session(monkeypatch)

        result = read(bad_url)

        assert result["success"] is False
        assert result["content"] == ""
        assert result["error"]
        session_cls.assert_not_called()

    def test_excessively_long_url_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config, "READ_MAX_URL_LENGTH", 40)
        session_cls, _ = _mock_session(monkeypatch)

        result = read("https://example.com/" + "a" * 50)

        assert result["success"] is False
        assert "maximum length" in result["error"].lower()
        session_cls.assert_not_called()


class TestSSRFProtection:
    """B. SSRF protection and redirect validation tests."""

    @pytest.mark.parametrize(
        "blocked_url",
        [
            "http://localhost/admin",
            "http://127.0.0.1/admin",
            "http://[::1]/admin",
            "http://10.0.0.5/internal",
            "http://172.16.0.1/internal",
            "http://192.168.1.1/router",
            "http://[fc00::1]/internal",
            "http://[fe80::1]/link-local",
            "http://169.254.169.254/latest/meta-data/",
        ],
    )
    def test_prohibited_hosts_and_ips_blocked(
        self, monkeypatch: pytest.MonkeyPatch, blocked_url: str
    ) -> None:
        session_cls, _ = _mock_session(monkeypatch)

        result = read(blocked_url)

        assert result["success"] is False
        assert result["error"]
        session_cls.assert_not_called()

    def test_hostname_resolving_to_private_ip_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch, ip="10.1.2.3")
        session_cls, _ = _mock_session(monkeypatch)

        result = read("https://internal.example.com/")

        assert result["success"] is False
        assert "10.1.2.3" not in result["error"]
        session_cls.assert_not_called()

    def test_hostname_with_mixed_public_and_private_ips_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _mixed_dns(host, port, *args, **kwargs):
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.0.10", 443)),
            ]

        monkeypatch.setattr(read_module.socket, "getaddrinfo", _mixed_dns)
        session_cls, _ = _mock_session(monkeypatch)

        result = read("https://dual.example.com/")

        assert result["success"] is False
        assert "192.168.0.10" not in result["error"]
        session_cls.assert_not_called()

    @pytest.mark.parametrize(
        "redirect_target",
        ["http://localhost/secret", "http://192.168.1.10/secret", "http://169.254.169.254/"],
    )
    def test_redirect_to_internal_destination_blocked(
        self, monkeypatch: pytest.MonkeyPatch, redirect_target: str
    ) -> None:
        _mock_public_dns(monkeypatch, ip="93.184.216.34")
        redirect_resp = _make_response(
            status_code=302,
            headers={"Location": redirect_target},
            body=b"",
        )
        _, session = _mock_session(monkeypatch, responses=[redirect_resp])

        result = read("https://example.com/start")

        assert result["success"] is False
        assert session.get.call_count == 1

    def test_redirect_limit_exceeded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(config, "READ_MAX_REDIRECTS", 2)
        _mock_public_dns(monkeypatch, ip="93.184.216.34")
        hop = _make_response(status_code=302, headers={"Location": "https://example.com/next"}, body=b"")
        _mock_session(monkeypatch, responses=[hop, hop, hop])

        result = read("https://example.com/start")

        assert result["success"] is False
        assert "redirect" in result["error"].lower()

    def test_dns_resolution_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fail_dns(*args, **kwargs):
            raise socket.gaierror("name resolution failed")

        monkeypatch.setattr(read_module.socket, "getaddrinfo", _fail_dns)

        result = read("https://nonexistent.invalid/")

        assert result["success"] is False
        assert "resolve" in result["error"].lower()


class TestHTTPHandling:
    """C. HTTP fetching and network error tests."""

    def test_successful_http_response_with_redirect(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch)
        r1 = _make_response(
            status_code=301,
            headers={"Location": "https://example.com/final"},
            body=b"",
        )
        r2 = _make_response(
            status_code=200,
            body=b"<html><head><title>Final</title></head><body><main><p>Content</p></main></body></html>",
        )
        _mock_session(monkeypatch, responses=[r1, r2])

        result = read("https://example.com/old")

        assert result["success"] is True
        assert result["url"] == "https://example.com/old"
        assert result["final_url"] == "https://example.com/final"
        assert result["title"] == "Final"
        assert result["content"] == "Content"

    @pytest.mark.parametrize(
        "exc",
        [
            requests.exceptions.ConnectionError("conn failed"),
            requests.exceptions.ConnectTimeout("connect timeout"),
            requests.exceptions.ReadTimeout("read timeout"),
            requests.exceptions.SSLError("bad cert"),
            requests.exceptions.TooManyRedirects("too many"),
        ],
    )
    def test_network_and_tls_exceptions_handled(
        self, monkeypatch: pytest.MonkeyPatch, exc: Exception
    ) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(monkeypatch, side_effect=exc)

        result = read("https://example.com/page")

        assert result["success"] is False
        assert result["error"]

    @pytest.mark.parametrize("status_code", [404, 403, 429, 500])
    def test_http_error_statuses_handled(
        self, monkeypatch: pytest.MonkeyPatch, status_code: int
    ) -> None:
        _mock_public_dns(monkeypatch)
        resp = _make_response(status_code=status_code)
        _mock_session(monkeypatch, responses=[resp, resp])

        result = read("https://example.com/err")

        assert result["success"] is False
        assert str(status_code) in result["error"]

    def test_retry_recovers_after_transient_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch)
        ok_resp = _make_response(body=b"<html><body><p>Recovered</p></body></html>")
        _, session = _mock_session(
            monkeypatch,
            side_effect=[requests.exceptions.ReadTimeout("slow"), ok_resp],
        )

        result = read("https://example.com/retry")

        assert result["success"] is True
        assert result["content"] == "Recovered"
        assert session.get.call_count == 2

    def test_empty_response_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(monkeypatch, responses=_make_response(body=b"   "))

        result = read("https://example.com/empty")

        assert result["success"] is False
        assert "empty" in result["error"].lower()

    def test_invalid_response_chunk_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(monkeypatch, responses=_make_response(chunks=["not-bytes"]))

        result = read("https://example.com/bad-chunk")

        assert result["success"] is False
        assert result["error"]


class TestResponseValidation:
    """D. Content-Type, encoding, and size limit tests."""

    def test_plain_text_response_supported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(
            monkeypatch,
            responses=_make_response(
                headers={"Content-Type": "text/plain; charset=utf-8"},
                body=b"Plain text line 1.\n\nPlain text line 2.",
            ),
        )

        result = read("https://example.com/readme.txt")

        assert result["success"] is True
        assert result["title"] == ""
        assert result["content"] == "Plain text line 1.\n\nPlain text line 2."

    @pytest.mark.parametrize(
        "content_type",
        [
            "application/json",
            "application/pdf",
            "image/png",
            "application/octet-stream",
            "video/mp4",
        ],
    )
    def test_unsupported_content_types_rejected(
        self, monkeypatch: pytest.MonkeyPatch, content_type: str
    ) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(
            monkeypatch,
            responses=_make_response(headers={"Content-Type": content_type}, body=b"binary"),
        )

        result = read("https://example.com/file")

        assert result["success"] is False
        assert "unsupported content-type" in result["error"].lower()

    def test_missing_content_type_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(monkeypatch, responses=_make_response(headers={}, body=b"<p>Hi</p>"))

        result = read("https://example.com/no-ct")

        assert result["success"] is False
        assert "content-type" in result["error"].lower()

    def test_invalid_encoding_falls_back_to_utf8(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch)
        resp = _make_response(
            encoding="nonexistent-encoding",
            body="<html><body><p>Café</p></body></html>".encode("utf-8"),
        )
        type(resp).apparent_encoding = property(
            lambda _: (_ for _ in ()).throw(
                RuntimeError("The content for this response was already consumed")
            )
        )
        _mock_session(monkeypatch, responses=resp)

        result = read("https://example.com/enc")

        assert result["success"] is True
        assert result["content"] == "Café"

    def test_utf8_html_without_charset_overrides_iso8859_1_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch)
        resp = _make_response(
            headers={"Content-Type": "text/html"},
            encoding="ISO-8859-1",
            body="<html><body><p>مرحبا Café</p></body></html>".encode("utf-8"),
        )
        _mock_session(monkeypatch, responses=resp)

        result = read("https://example.com/utf8-no-charset")

        assert result["success"] is True
        assert result["content"] == "مرحبا Café"

    def test_explicit_iso8859_1_charset_is_respected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch)
        resp_latin1 = _make_response(
            headers={"Content-Type": "text/html; charset=iso-8859-1"},
            encoding="ISO-8859-1",
            body="<html><body><p>Café</p></body></html>".encode("iso-8859-1"),
        )
        # Bytes b"\xc3\xa9" are valid UTF-8 ("é"), so this proves explicit charset wins over UTF-8.
        resp_ambiguous = _make_response(
            headers={"Content-Type": "text/html; charset=iso-8859-1"},
            encoding="ISO-8859-1",
            body="<html><body><p>Ã©</p></body></html>".encode("iso-8859-1"),
        )
        _mock_session(monkeypatch, responses=[resp_latin1, resp_ambiguous])

        result_latin1 = read("https://example.com/explicit-latin1")
        result_ambiguous = read("https://example.com/explicit-latin1-ambiguous")

        assert result_latin1["success"] is True
        assert result_latin1["content"] == "Café"
        assert result_ambiguous["success"] is True
        assert result_ambiguous["content"] == "Ã©"

    def test_response_exceeding_max_bytes_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "READ_MAX_RESPONSE_BYTES", 50)
        _mock_public_dns(monkeypatch)
        _mock_session(
            monkeypatch,
            responses=_make_response(chunks=[b"a" * 30, b"b" * 30]),
        )

        result = read("https://example.com/huge")

        assert result["success"] is False
        assert "maximum allowed size" in result["error"].lower()


class TestHTMLExtractionAndCleaning:
    """E & F. HTML extraction and text cleaning tests."""

    def test_article_preferred_and_noise_removed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        html = """
        <html>
          <head>
            <title>  AI   Article  </title>
            <style>.x { color: red; }</style>
          </head>
          <body>
            <header>Site Header</header>
            <nav>Home | About</nav>
            <main>
              <div class="sidebar">Sidebar noise</div>
              <article>
                <header><h1>Article Heading</h1></header>
                <p>First paragraph &amp; details.</p>
                <div class="cookie-banner">Accept cookies</div>
                <script>alert('xss')</script>
                <p>Second paragraph.</p>
                <footer>Author: Alice</footer>
              </article>
            </main>
            <footer>Site Footer</footer>
          </body>
        </html>
        """
        _mock_public_dns(monkeypatch)
        _mock_session(monkeypatch, responses=_make_response(body=html.encode("utf-8")))

        result = read("https://example.com/article")

        assert result["success"] is True
        assert result["title"] == "AI Article"
        assert "Article Heading" in result["content"]
        assert "First paragraph & details." in result["content"]
        assert "Second paragraph." in result["content"]
        assert "Author: Alice" in result["content"]
        assert "Site Header" not in result["content"]
        assert "Home | About" not in result["content"]
        assert "Accept cookies" not in result["content"]
        assert "alert" not in result["content"]

    def test_main_and_body_fallback_and_malformed_html(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch)
        malformed = b"<html><body><main><p>Unclosed paragraph<p>Second line</main>"
        _mock_session(monkeypatch, responses=_make_response(body=malformed))

        result = read("https://example.com/malformed")

        assert result["success"] is True
        assert result["title"] == ""
        assert "Unclosed paragraph" in result["content"]
        assert "Second line" in result["content"]

    def test_empty_body_returns_empty_content(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(
            monkeypatch,
            responses=_make_response(body=b"<html><body><script>var x=1;</script></body></html>"),
        )

        result = read("https://example.com/empty-body")

        assert result["success"] is True
        assert result["content"] == ""
        assert result["truncated"] is False

    def test_unicode_arabic_mixed_and_whitespace_cleaning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        html = (
            "<html><body><p>مرحبا   بكم\tفي   AI 2026!</p>"
            "\n\n\n\n<p>السطر   الثاني: 1, 2, 3.</p></body></html>"
        )
        _mock_public_dns(monkeypatch)
        _mock_session(monkeypatch, responses=_make_response(body=html.encode("utf-8")))

        result = read("https://example.com/ar")

        assert result["success"] is True
        assert result["content"] == "مرحبا بكم في AI 2026!\n\nالسطر الثاني: 1, 2, 3."


class TestTruncation:
    """G. Content length limitation tests."""

    def test_below_and_exact_limit_not_truncated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "READ_MAX_CONTENT_LENGTH", 11)
        _mock_public_dns(monkeypatch)
        _mock_session(
            monkeypatch,
            responses=_make_response(
                headers={"Content-Type": "text/plain"},
                body=b"Hello world",
            ),
        )

        result = read("https://example.com/exact")

        assert result["success"] is True
        assert result["content"] == "Hello world"
        assert result["truncated"] is False

    def test_above_limit_truncates_on_word_boundary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(config, "READ_MAX_CONTENT_LENGTH", 14)
        _mock_public_dns(monkeypatch)
        _mock_session(
            monkeypatch,
            responses=_make_response(
                headers={"Content-Type": "text/plain"},
                body=b"Hello wonderful world",
            ),
        )

        result = read("https://example.com/long")

        assert result["success"] is True
        assert result["truncated"] is True
        assert len(result["content"]) <= 14
        assert result["content"] == "Hello"


class TestIntegrationWithAgent:
    """H. Integration tests with ToolRegistry and ReActController."""

    def test_read_registered_in_default_registry(self) -> None:
        registry = create_default_registry()
        assert registry.has("read")
        assert "read(url)" in registry.format_descriptions()

    def test_search_then_read_workflow_and_failed_read_recovery(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _mock_public_dns(monkeypatch)
        _mock_session(
            monkeypatch,
            responses=_make_response(
                body=b"<html><head><title>AI Guide</title></head><body><article><p>ReAct combines reasoning and acting.</p></article></body></html>"
            ),
        )

        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.__enter__.return_value = mock_ddgs_instance
        mock_ddgs_instance.__exit__.return_value = False
        mock_ddgs_instance.text.return_value = [
            {"title": "AI Guide", "href": "https://example.com/react", "body": "Guide snippet"}
        ]
        monkeypatch.setattr(search_module, "DDGS", MagicMock(return_value=mock_ddgs_instance))

        responses = iter(
            [
                "Thought: Search first.\nAction: search\nAction Input: ReAct agents",
                "Thought: Try reading blocked local URL.\nAction: read\nAction Input: http://127.0.0.1/secret",
                "Thought: Read the search result URL instead.\nAction: read\nAction Input: https://example.com/react",
                "Thought: I now have the answer.\nFinal Answer: ReAct combines reasoning and acting.",
            ]
        )

        result = react(
            question="What does ReAct combine?",
            llm_fn=lambda _: next(responses),
            registry=create_default_registry(),
            trace_dir=tmp_path,
            save_trace=False,
        )

        assert result.status == "success"
        assert result.answer == "ReAct combines reasoning and acting."
        assert result.steps_taken == 4

        failed_read_obs = json.loads(result.trace["steps"][1]["observation"])
        assert failed_read_obs["success"] is False
        assert failed_read_obs["error"]

        good_read_obs = json.loads(result.trace["steps"][2]["observation"])
        assert good_read_obs["success"] is True
        assert "ReAct combines reasoning and acting." in good_read_obs["content"]
