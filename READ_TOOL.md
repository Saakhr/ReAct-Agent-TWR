# ReAct Agent - Web Read Tool

## Read Tool Overview

The Web Read Tool (`src/tools/read.py`) fetches a public web page by URL, validates the destination against SSRF rules, parses HTML using BeautifulSoup, cleans the extracted text, and returns a truncated structured dictionary for the ReAct agent.

It is responsible only for retrieving and extracting page content—it never summarizes pages with an LLM or executes instructions found inside web pages.

## Dependencies

Add and install the required packages listed in `requirements.txt`:

- `requests>=2.34.2,<3.0.0` — Synchronous HTTP fetching with timeouts, TLS verification, and streaming size limits.
- `beautifulsoup4>=4.15.0,<5.0.0` — HTML parsing and DOM element removal via Python's built-in `html.parser`.

```bash
pip install -r requirements.txt
```

## Configuration

All Read Tool settings are managed in `src/config.py`:

| Setting | Default | Description |
|---|---|---|
| `READ_TIMEOUT` | `10.0` | Connect and read timeout in seconds |
| `READ_MAX_CONTENT_LENGTH` | `3000` | Maximum extracted text length in characters |
| `READ_MAX_RESPONSE_BYTES` | `2_000_000` | Maximum downloaded response body size in bytes |
| `READ_MAX_REDIRECTS` | `5` | Maximum HTTP redirect hops allowed |
| `READ_MAX_URL_LENGTH` | `2048` | Maximum accepted URL length in characters |
| `READ_ALLOWED_PORTS` | `(80, 443)` | Allowed destination TCP ports |
| `READ_USER_AGENT` | `"ReAct-Agent-TWR/1.0"` | `User-Agent` header sent on requests |

## Public Interface & Return Structure

```python
from src.tools.read import read

result = read("https://example.com/article")
```

### Success Response

```python
{
    "success": True,
    "url": "https://example.com/article",
    "final_url": "https://example.com/article",
    "title": "Example Article",
    "content": "Extracted page content...",
    "truncated": False,
    "error": None,
}
```

### Failure Response

```python
{
    "success": False,
    "url": "https://example.com/article",
    "final_url": "https://example.com/article",
    "title": "",
    "content": "",
    "truncated": False,
    "error": "A descriptive error message",
}
```

`create_default_registry()` in `src/tools/registry.py` registers `read(url)` automatically so `ToolRegistry.execute("read", url)` serializes the returned dictionary to JSON for the ReAct controller's `Observation:`.

## Security & Validation

### URL Validation
- Rejects `None`, non-strings, empty/whitespace-only strings, control characters, and URLs exceeding `READ_MAX_URL_LENGTH`.
- Allows only `http` and `https` schemes.
- Rejects embedded credentials (`user:pass@host`), missing hostnames, invalid Unicode/IDNA hostnames, and ports outside `READ_ALLOWED_PORTS`.

### SSRF Protection
- Blocks `localhost`, `*.localhost`, `*.local`, and `*.internal`.
- Resolves hostnames via `socket.getaddrinfo` and rejects any destination where **any** resolved IP is private, loopback, link-local, multicast, reserved, unspecified, IPv4-mapped private, or in `169.254.0.0/16` (cloud metadata).
- Disables automatic `requests` redirects (`allow_redirects=False`) and manually validates every `Location` redirect target before following it, up to `READ_MAX_REDIRECTS`.
- Keeps TLS certificate verification enabled (`verify=True`).
- Avoids leaking internal IP addresses in error messages.

### Known Security Limitations
- Standard `requests`/`urllib3` performs its own DNS lookup when opening the TCP socket after `socket.getaddrinfo` validation. Without a custom socket/transport pinning the resolved IP, a rapid DNS rebinding attack between validation and connection (TOCTOU) cannot be completely prevented.

## HTTP Fetching, Extraction & Cleaning

1. **HTTP Fetching**: Uses `requests.Session` with `(timeout, timeout)`, `stream=True`, and bounded retries (`1` retry on transient connection/timeout errors or HTTP `429`/`500`/`502`/`503`/`504`). Never retries validation, security, or `4xx` client errors.
2. **Response Validation**: Checks `Content-Type` (supports `text/html`, `application/xhtml+xml`, and `text/plain`), rejects binary types (PDF, JSON, images, archives, video), enforces `READ_MAX_RESPONSE_BYTES` via `Content-Length` and streaming chunks, and rejects empty bodies.
3. **HTML Extraction**: Selects content in priority order (`<article>` → `<main>` → common content selectors → `<body>`), removes `script`, `style`, `noscript`, `svg`, `iframe`, `nav`, `aside`, `form`, and ad/cookie noise while preserving `<header>`/`<footer>` nested inside `<article>`.
4. **Text Cleaning & Truncation**: Preserves paragraph breaks, Unicode, and Arabic text; truncates extracted text to `READ_MAX_CONTENT_LENGTH` on word boundaries when possible and sets `truncated: True`.

## Error Handling & Logging

Internal helpers raise typed `ReadError` subclasses (`ReadConfigurationError`, `ReadValidationError`, `ReadSecurityError`, `ReadConnectionError`, `ReadTimeoutError`, `ReadHTTPError`, `ReadResponseError`, `ReadExtractionError`). `read()` catches `ReadError`, logs a warning without exposing credentials or full page bodies, and returns the structured failure dictionary.

## Running Tests

```bash
python -m pytest tests/test_read.py -v
```

Run the full suite:

```bash
python -m pytest -v
```
