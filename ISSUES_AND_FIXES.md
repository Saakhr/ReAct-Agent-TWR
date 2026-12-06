# Issues Encountered & Fixes Log

This document records the codebase, runtime, and live-LLM issues encountered while building, hardening, and testing **ReAct-Agent-TWR**, along with their root causes, implemented fixes, and observed verification results.

---

## 1. Live Ollama (`llama3`) Issues

| # | Issue Observed | Root Cause | Fix Implemented | Files |
|---|---|---|---|---|
| 1 | **Installed Ollama model not detected** | `AGENT_DEFAULT_MODEL` targeted an exact un-tagged name and CLI ignored `OLLAMA_MODEL` / `ollama.list()`, failing when only tagged variants (`llama3:8b-instruct-q3_K_S` or `llama3:latest`) were installed. | Added `detect_ollama_model()` to query `ollama.list()` (matching exact, `:latest`, `:tag` prefix, or first non-embedding model) and added `OLLAMA_MODEL` support in `resolve_model_name()`. | `src/agent.py`, `src/main.py`, `.env.example` |
| 2 | **3-bit quantization (`q3_K_S`) loop degradation** | `llama3:8b-instruct-q3_K_S` (`3.7 GB`) repeatedly failed to emit `Final Answer:` even when the exact answer was present in `Observation:` and duplicate-call feedback instructed it to finish. | Pulled standard `llama3:latest` (`Q4_0`, `4.7 GB`). | Local Ollama |
| 3 | **Literal placeholder copying (`query`, `url`, `expression`)** | Without a concrete example, small 8B models copied parameter names from `- search(query)` / `- read(url)` directly into `Action Input:`. | Added few-shot examples + explicit rules in `REACT_SYSTEM_PROMPT`, plus `_check_placeholder_input()` in `ReActController.run()` to intercept placeholders before tool execution. | `src/prompts.py`, `src/agent.py` |
| 4 | **Repeated identical tool-call loops** | Models re-issued the exact same `search` query or re-read the same 3,000-char truncated URL until `max_steps=8`. | Added per-run `executed_calls` tracking (`_normalize_tool_input()`) in `ReActController.run()` to block duplicate calls and return a corrective error `Observation:`. | `src/agent.py`, `src/prompts.py` |
| 5 | **Context window truncation across steps** | Omitting `num_ctx` left Ollama at its smaller default runtime context window, truncating system rules and early observations as 3,000-char `read` outputs accumulated. | Added `AGENT_OLLAMA_NUM_CTX` (`8192` in `src/config.py`) and forwarded `num_ctx` in `_default_ollama_llm()` `options` (validated as a positive non-bool `int`). | `src/config.py`, `src/agent.py` |
| 6 | **Example bleed, negative-rule priming & greeting failure (`hello`)** | Placing instructions, examples, `"Now answer the real question:"`, and forbidden examples (`"Action: final answer"`, `"Action Input: None"`) inside a single `user` message caused `llama3:8b` to treat `"hello"` as a placeholder (`Action: none` / `Action Input: None`) or continue the `Lyon vs Nice` example. | Separated examples from the active question with `=== TASK ===`, added a direct-reply `Example 1` (`hi` → `Final Answer:`), removed negative-template strings, and split `=== TASK ===` into `role: "system"` and `role: "user"` messages inside `_default_ollama_llm()`. | `src/prompts.py`, `src/agent.py` |
| 7 | **Trailing commentary breaking `read()` URLs** | `llama3:latest` occasionally appended `\n\nPlease wait for the results...` after `Action Input: https://...`, failing URL validation (`URL contains invalid control characters`). | Truncated unquoted `Action Input:` at the first blank line (`\n\s*\n`) in `parse_action()` while preserving multiline quoted inputs. | `src/action_parser.py` |

### Live Ollama Verification After Fixes (`llama3:8b` / `llama3:latest`)
- **Greeting (`"hello"`)**: `status=success`, `steps=1/8`, `elapsed=7.58s` → `"Hello! What would you like me to research or calculate?"`
- **Factual search (`Q01`)**: `status=success`, `steps=2/8`, `elapsed=16.81s` → `"Python 3.15.0 was officially released on October 9, 2026."`

---

## 2. Live OpenRouter & Web Search Issues

| # | Issue Observed | Root Cause | Status / Notes |
|---|---|---|---|
| 1 | **OpenRouter free-tier keep-alive stalls (`Q21` Step 2)** | On `nvidia/nemotron-3.5-super-vl:free`, OpenRouter returned `HTTP 200` headers in `3.17s` and streamed periodic keep-alive bytes (`88` bytes after `21.58s`) while queued/processing. Because keep-alives arrive inside the idle read timeout (`60.0s`), `httpx`'s per-read timeout resets and the call can hang past `90s`–`180s` instead of raising `APITimeoutError`. | Documented limitation for free-tier keep-alive streams; `Q01` (`6` steps, `56.03s`) and `Q11` (`3` steps, `17.89s`) completed accurately (`EXIT=0`). |
| 2 | **Intermittent empty `ddgs` search results (`[]`) & timeouts** | Live DuckDuckGo queries occasionally return `[]` or time out depending on query phrasing or transient throttling. When `[]` occurs on post-2024 facts, models may assume the topic does not exist (`Q06` on both `llama3` and `nemotron-3.5-lightning`) or drift to earlier years. | Documented in [`reports/evaluation_report.md`](reports/evaluation_report.md); models are prompted to broaden/rephrase queries instead of repeating identical searches. |
| 3 | **OpenRouter `:free` shared-pool & daily request rate limits (`HTTP 429`)** | `google/gemma-4-26b-a4b-it:free` and `google/gemma-4-31b-it:free` consistently returned upstream `HTTP 429` (`upstream_provider_shared_pool`). After switching to `nvidia/nemotron-3.5-lightning:free`, OpenRouter completed **Q01–Q11** (`9/11` correct) in run 1, **Q12–Q20** (`6/9` correct) in resumed run 2, and **Q21–Q29** (`4/9` correct) in resumed run 3 before hitting `free-models-per-day` at `Q30` Step 1; after the daily reset, isolated **Q30** completed cleanly (`5` steps) along with the full `30/30` Vanilla OpenRouter sweep. | Added exponential-backoff `429` retry wrapper and incremental `--resume` checkpointing in `src/evaluation/run_eval.py`; completed all `30/30` OpenRouter ReAct (`20/30 = 66.67%`) and Vanilla (`2/30 = 6.67%`) evaluations with `0` remaining API errors. |
| 4 | **`nemotron-3.5-lightning:free` inline `Action:` format errors & `calc` date-string failures** | `nemotron-3.5-lightning:free` frequently emitted `Thought: ...Action:` without a separating newline (recovering in later steps, e.g., `Q24`, `Q30`, though losing 4/8 steps in `Q22` and 2/8 in `Q29` to `max_steps=8`), while `llama3` passed string dates (`"18 October 2026 - 12 April 2026"`) to `calc` in `Q14–Q15`. | Controller parse-error recovery preserved runs (`0` unhandled crashes); inline `Action:` formatting and arithmetic/date gaps documented in [`reports/evaluation_report.md`](reports/evaluation_report.md). |

---

## 3. Core Pipeline, Tool & CLI Bugs Fixed

| Component | Issue | Fix Implemented |
|---|---|---|
| `src/action_parser.py` | Case-sensitive tool names; missing quote stripping on `Action Input:`; `Observation:` stop matching mid-argument/inside quotes; multi-step `Action Input:` mis-pairing across headers; empty `Thought:` swallowing next line; `Action: Finish` + `Final Answer:` unsupported; markdown wrappers (`**search("...")**`) and `search ("foo")` rejected. | Exposed public `truncate_at_stop()` using quote-aware line-start boundary detection (`_find_label_boundary()`); normalized tool names case-insensitively; hardened `_strip_matching_quotes()` and `_strip_markdown_wrappers()`; checked `tool(arg)` before `Action Input:`; scoped `Action Input:` before intervening headers; fixed `Thought[ \t]*:`. |
| `src/agent.py` | Unbounded `raw_response` appended to prompt history; structured JSON tool failures (`{"success": false}`) not recorded in `trace["steps"][i]["error"]`; `max_steps=True` accepted because `isinstance(True, int)` is `True`; `react()` missing `temperature` parameter. | Added `_append_history()` using `truncate_at_stop()`; surfaced JSON `success is False` errors into `error_msg` and `observation` events; rejected `bool` in `max_steps` / `num_ctx` validation; added `temperature` to `react()`. |
| `src/prompts.py` | Untrusted search snippets and web pages lacked prompt-injection framing. | Added explicit untrusted-data / anti-injection framing in `REACT_SYSTEM_PROMPT`. |
| `src/tools/read.py` | UTF-8 Arabic/accented pages served with `Content-Type: text/html` (no `charset=`) defaulted to `ISO-8859-1` in `requests`, causing mojibake. | Added `_extract_declared_charset()` and updated `_decode_body()` to prioritize declared `charset=` only when explicit, otherwise trying `utf-8` before `charset_normalizer`, `response.encoding`, and `latin-1`. |
| `src/tools/search.py` | Malformed URL ports (`:abc`, `:99999`) crashed `_canonicalize_url_for_dedup()`; `retry_after` had no upper clamp. | Validated `parsed.port` inside `_parse_valid_http_url()`; added `SEARCH_MAX_RETRY_DELAY = 30.0` in `src/config.py` and clamped `_compute_retry_delay()`. |
| `src/tools/registry.py` | Bare `except ImportError: pass` in `create_default_registry()` silently hid internal `src.*` bugs. | Logged warnings only for missing third-party `ModuleNotFoundError`s and re-raised internal `src.*` or symbol-level `ImportError`s. |
| `src/trace_logger.py` | `duration_seconds` differed between `finish()` and `save()` if time elapsed between them. | Froze `self._duration_seconds` inside `finish()` and returned it from `to_dict()`. |
| `src/main.py` | `build_openrouter_llm()` needed single-client reuse, timeout, and empty-`choices` checks; `run_question()` needed `stop` forwarding; `REACT_PROVIDER` / `--provider` needed case normalization; REPL lacked `KeyboardInterrupt` recovery during `run_question()`. | Constructed `OpenAI(..., timeout=...)` once per callable, checked `choices`/`message`, forwarded `stop`, normalized/validated provider names consistently, and caught `KeyboardInterrupt` inside `_run_repl()`. |
| Repository hygiene | Tracked `.pyc` bytecode files persisted across merges; `requirements.txt` had unpinned ranges and lacked runtime CLI dependencies. | Untracked `.pyc` files via `git rm --cached`, expanded `.gitignore`, and pinned exact versions in `requirements.txt`. |

---

## 4. Verification Summary

- **Automated test suite**: `.venv/bin/python -m pytest -q` → **283 passed, 0 failed** (`tests/test_tools.py`, `tests/test_read.py`, `tests/test_calc.py`, `tests/test_agent.py`, `tests/test_main.py`, `tests/test_eval.py`, with mocked network, DNS, `ddgs`, `ollama`, and `openai` calls).
- **30-question benchmark (`30/30` ReAct vs. Vanilla)**: See [`reports/evaluation_report.md`](reports/evaluation_report.md):
  - `ollama/llama3`: ReAct **`11/30` (`36.67%`)** vs. Vanilla **`1/30` (`3.33%`)** (`+33.34 pp`)
  - `openrouter/nvidia/nemotron-3.5-lightning:free`: ReAct **`20/30` (`66.67%`)** vs. Vanilla **`2/30` (`6.67%`)** (`+60.00 pp`)
