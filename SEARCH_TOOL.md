# ReAct Agent - Search Tool

## Search Tool Overview

The Search Tool (`src/tools/search.py`) provides synchronous web search via DuckDuckGo using the [`ddgs`](https://pypi.org/project/ddgs/) library (`>=9.16.1,<10.0.0`). It validates queries, executes bounded retries on transient failures, normalizes and deduplicates results, and returns structured metadata for the ReAct Agent.

## Installation

Install the project dependencies into your virtual environment:

```bash
pip install -r requirements.txt
```

## Configuration

All Search Tool settings are managed in `src/config.py`:

| Setting | Default | Description |
|---|---|---|
| `SEARCH_MAX_RESULTS` | `3` | Maximum number of normalized results returned |
| `SEARCH_TIMEOUT` | `10.0` | Timeout in seconds passed to `DDGS(timeout=...)` |
| `SEARCH_MAX_QUERY_LENGTH` | `500` | Maximum accepted query length in characters |
| `SEARCH_MAX_RETRIES` | `2` | Maximum additional retry attempts on transient errors |
| `SEARCH_RETRY_DELAY` | `1.0` | Initial retry delay in seconds (exponential backoff) |
| `SEARCH_BACKEND` | `"auto"` | `ddgs` text search backend |

To increase or decrease the number of returned results (for example, to `5` or `1`), update `SEARCH_MAX_RESULTS` in `src/config.py` without modifying `src/tools/search.py`. Similarly, adjust `SEARCH_TIMEOUT` in `src/config.py` to change the request timeout.

> **Timeout note:** `ddgs` passes `timeout` to its underlying `primp` HTTP client and `concurrent.futures.wait`. This prevents indefinite hangs on stalled sockets, though HTTP client timeouts apply per-operation rather than acting as a hard wall-clock ceiling across retries.

## Usage

```python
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

try:
    results = search("What are AI agents?")
except SearchValidationError as exc:
    # Handle missing, empty, non-string, oversized, or invalid-character queries
    print(f"Invalid query: {exc}")
except SearchConfigurationError as exc:
    # Handle invalid settings in src/config.py
    print(f"Invalid configuration: {exc}")
except (SearchTimeoutError, SearchConnectionError, SearchRateLimitError) as exc:
    # Handle transient network/service failures after retries are exhausted
    print(f"Temporary search failure: {exc}")
except (SearchServiceError, SearchResponseError, SearchError) as exc:
    # Handle permanent search service or malformed response errors
    print(f"Search failed: {exc}")
```

### Interpreting Results

Each item in the returned list has the exact structure:

```python
{
    "title": "Introduction to AI Agents",
    "url": "https://example.com/ai-agents",
    "snippet": "An introduction to AI agents...",
    "position": 1,
    "source": "example.com",
}
```

An empty list (`[]`) means the search succeeded but returned no usable results. Technical failures always raise a `SearchError` subclass rather than returning `[]`.

## Security & Validation Considerations

- **Query validation**: Rejects `None`, non-strings, empty/whitespace-only queries, queries exceeding `SEARCH_MAX_QUERY_LENGTH`, and invalid Unicode control characters (`Cc` except `\t`, `\n`, `\r`) before calling `ddgs`.
- **URL filtering**: `_parse_valid_http_url()` accepts only `http` and `https` URLs with a valid hostname, rejecting `javascript:`, `ftp://`, `mailto:`, and relative URLs.
- **Safe logging**: Logs only an 80-character query preview (`_query_preview`) and never logs raw provider responses or credentials.
- **Untrusted results**: Search snippets and URLs come from external search engines and are passed to `read` or the LLM strictly as data.

## Running Tests

```bash
python -m pytest tests/test_tools.py -v
```

`tests/test_tools.py` contains **58 unit tests** (with mocked `DDGS` clients and no live internet dependency) covering default/configured `max_results`, query validation (including Arabic/Unicode and operators), config validation, response normalization/deduplication, error mapping, retries/backoff, `retry_after`, and logging.
