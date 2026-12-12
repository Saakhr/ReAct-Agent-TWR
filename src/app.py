"""Gemini-style Gradio web interface for ReAct-Agent."""

from __future__ import annotations

try:
    import spaces as _spaces  # Must load before any CUDA imports on ZeroGPU Spaces
except ImportError:
    _spaces = None

import html
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from src import config
from src.agent import AgentResult, ReActController
from src.main import build_llm_fn, resolve_model_name, resolve_provider

load_dotenv()

_DEFAULT_OBS_PREVIEW_CHARS = 900

_OLLAMA_PRESET_MODELS: tuple[str, ...] = (
    "llama3.2:3b",
    "llama3:8b-instruct-q3_K_S",
)

_OPENROUTER_PRESET_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-26b-a4b-it:free",
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Space+Mono:wght@400;700&family=Work+Sans:wght@400;500;600&display=swap');

:root {
    --bg-paper: #FCF9F4;
    --bg-sidebar: #F6F3EE;
    --bg-bubble: #F0EDE9;
    --bg-elevated: #FFFFFF;
    --crimson: #932616;
    --crimson-hover: #B43E2B;
    --teal: #336574;
    --teal-soft: #B5E8F9;
    --teal-dark: #164D5C;
    --text-primary: #1C1C19;
    --text-muted: #58413D;
    --border-hairline: #DFBFBA;
    --obs-green: #1E6F50;
    --obs-soft: #D3F2E3;
    --obs-dark: #0B4630;
}

body, .gradio-container {
    background: var(--bg-paper) !important;
    color: var(--text-primary) !important;
    font-family: 'Work Sans', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1360px !important;
    margin: 0 auto !important;
    padding: 16px 20px 32px !important;
}

/* Sidebar */
.meridian-sidebar {
    background: var(--bg-sidebar) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 16px !important;
    padding: 18px 16px !important;
}

.brand-wordmark {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    margin: 0 0 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.brand-dot {
    width: 10px;
    height: 10px;
    border-radius: 9999px;
    background: var(--crimson);
    display: inline-block;
}

.sidebar-status-pill {
    margin-top: 14px;
    padding: 7px 12px;
    border-radius: 9999px;
    background: var(--obs-soft);
    color: var(--obs-dark);
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.sidebar-status-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background: var(--obs-green);
}

/* Top bar */
.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 4px 14px;
    border-bottom: 1px solid var(--border-hairline);
    margin-bottom: 18px;
}

.top-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 9999px;
    background: var(--bg-sidebar);
    border: 1px solid var(--border-hairline);
    color: var(--text-primary);
    font-size: 0.84rem;
    font-weight: 500;
}

.top-badge {
    padding: 5px 12px;
    border-radius: 9999px;
    background: var(--teal-soft);
    color: var(--teal-dark);
    font-size: 0.78rem;
    font-weight: 600;
}

/* Centered conversation stream */
.chat-stream {
    max-width: 820px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 22px;
    padding: 6px 4px 18px;
}

.welcome-hero {
    text-align: center;
    padding: 36px 18px 20px;
}

.welcome-title {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 2.05rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 8px;
}

.welcome-sub {
    color: var(--text-muted);
    font-size: 0.98rem;
    margin: 0;
}

.user-row {
    display: flex;
    justify-content: flex-end;
}

.user-bubble {
    background: var(--bg-bubble);
    color: var(--text-primary);
    border: 1px solid var(--border-hairline);
    border-radius: 20px;
    padding: 12px 18px;
    max-width: 78%;
    font-size: 0.97rem;
    line-height: 1.5;
}

.agent-row {
    display: flex;
    align-items: flex-start;
    gap: 14px;
}

.agent-avatar {
    width: 32px;
    height: 32px;
    min-width: 32px;
    border-radius: 9999px;
    background: var(--crimson);
    color: #FFFFFF;
    font-family: 'Fraunces', Georgia, serif;
    font-weight: 600;
    font-size: 0.92rem;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
}

.agent-stack {
    flex: 1;
    min-width: 0;
}

/* Collapsible thinking accordion */
.thinking-accordion {
    background: var(--bg-sidebar);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    margin-bottom: 12px;
    overflow: hidden;
}

.thinking-accordion summary {
    cursor: pointer;
    padding: 10px 14px;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-muted);
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.thinking-accordion summary::-webkit-details-marker {
    display: none;
}

.thinking-meta {
    font-family: 'Space Mono', monospace;
    font-size: 0.76rem;
    color: var(--teal);
}

.thinking-body {
    border-top: 1px solid var(--border-hairline);
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    background: var(--bg-elevated);
}

.react-step {
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding-bottom: 8px;
    border-bottom: 1px dashed rgba(223, 191, 186, 0.7);
}

.react-step:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.phase-line {
    display: flex;
    align-items: baseline;
    gap: 10px;
    font-size: 0.88rem;
    line-height: 1.5;
}

.phase-tag {
    font-family: 'Space Mono', monospace;
    font-size: 0.74rem;
    font-weight: 700;
    min-width: 72px;
    text-transform: uppercase;
}

.tag-thought { color: var(--crimson); }
.tag-action  { color: var(--teal); }
.tag-observe { color: var(--obs-green); }
.tag-error   { color: var(--crimson); }

.obs-box {
    margin: 2px 0 0 82px;
    padding: 8px 10px;
    border-radius: 8px;
    background: var(--bg-sidebar);
    border: 1px solid var(--border-hairline);
    font-family: 'Space Mono', monospace;
    font-size: 0.77rem;
    color: var(--text-primary);
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 200px;
    overflow-y: auto;
}

.answer-prose {
    background: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    padding: 16px 18px;
    font-size: 0.98rem;
    line-height: 1.65;
    color: var(--text-primary);
}

.source-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
}

.source-chip {
    display: inline-flex;
    align-items: center;
    padding: 4px 11px;
    border-radius: 9999px;
    background: var(--teal-soft);
    color: var(--teal-dark);
    font-size: 0.77rem;
    font-weight: 600;
    text-decoration: none;
    border: 1px solid rgba(51, 101, 116, 0.25);
}

.source-chip:hover {
    filter: brightness(0.96);
}

/* Composer */
.composer-wrap {
    max-width: 820px;
    margin: 12px auto 0;
    background: var(--bg-sidebar) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 24px !important;
    padding: 12px 14px !important;
    box-shadow: 0 6px 24px rgba(28, 28, 25, 0.05);
}

.composer-caption {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.78rem;
    margin-top: 8px;
}

button.primary {
    background: var(--crimson) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9999px !important;
    font-weight: 600 !important;
}

button.primary:hover {
    background: var(--crimson-hover) !important;
}

button.secondary {
    border-radius: 9999px !important;
    border: 1px solid var(--border-hairline) !important;
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
}
"""


def _truncate_text(text: str, max_chars: int = _DEFAULT_OBS_PREVIEW_CHARS) -> str:
    """Truncate very long observation blocks for readable UI display."""
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars].rstrip()}\n... [truncated, {len(text)} chars total]"


def get_model_choices(provider: str) -> list[str]:
    """Return selectable model choices for ``provider``, including presets."""
    normalized = (provider or "ollama").strip().lower()
    seen: list[str] = []

    def _add(name: str | None) -> None:
        clean = (name or "").strip()
        if clean and clean not in seen:
            seen.append(clean)

    if normalized == "openrouter":
        _add(os.environ.get("OPENROUTER_MODEL"))
        _add(os.environ.get("REACT_MODEL"))
        for item in _OPENROUTER_PRESET_MODELS:
            _add(item)
        return seen

    _add(os.environ.get("OLLAMA_MODEL"))
    _add(os.environ.get("REACT_MODEL"))
    for item in _OLLAMA_PRESET_MODELS:
        _add(item)

    try:
        import ollama

        listing = ollama.list()
        models = getattr(listing, "models", None)
        if models is None and isinstance(listing, dict):
            models = listing.get("models", [])
        for entry in models or []:
            name = getattr(entry, "model", None) or (
                entry.get("model") or entry.get("name")
                if isinstance(entry, dict)
                else None
            )
            _add(name)
    except Exception:
        pass

    return seen


def _default_ui_model(provider: str) -> str:
    """Return a safe default model for the UI dropdown."""
    choices = get_model_choices(provider)
    if (provider or "").strip().lower() == "ollama":
        env_model = (
            os.environ.get("OLLAMA_MODEL") or os.environ.get("REACT_MODEL") or ""
        ).strip()
        if env_model:
            return env_model
        if "llama3.2:3b" in choices:
            return "llama3.2:3b"
    return choices[0] if choices else config.AGENT_DEFAULT_MODEL


def extract_sources_from_trace(trace: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract unique ``(label, url)`` pairs from search/read observations."""
    sources: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    for entry in trace.get("steps") or []:
        obs = entry.get("observation")
        if not isinstance(obs, str) or not obs.strip().startswith(("[", "{")):
            continue
        try:
            parsed = json.loads(obs)
        except (TypeError, ValueError):
            continue

        items = parsed if isinstance(parsed, list) else [parsed]
        for item in items:
            if not isinstance(item, dict):
                continue
            url = (item.get("url") or item.get("final_url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            label = (
                (item.get("source") or item.get("title") or url).strip()[:42]
            )
            sources.append((label, url))

    return sources[:6]


def format_trace_markdown(trace: dict[str, Any]) -> str:
    """Format a ReAct trace dictionary into readable Markdown steps."""
    steps = trace.get("steps") or []
    if not steps:
        return "_No reasoning steps recorded._"

    sections: list[str] = []
    for entry in steps:
        step_num = entry.get("step", "?")
        duration = entry.get("duration_seconds", 0.0)
        lines = [f"### Step {step_num} ({duration:.2f}s)"]

        thought = (entry.get("thought") or "").strip()
        if thought:
            lines.append(f"**Thought:** {thought}")

        action = entry.get("action")
        action_input = entry.get("action_input")
        if action:
            lines.append(f"**Action:** `{action}`")
            if action_input is not None:
                lines.append(f"**Action Input:** `{action_input}`")

        observation = entry.get("observation")
        if observation is not None:
            lines.append(
                f"**Observation:**\n```text\n{_truncate_text(str(observation))}\n```"
            )

        error = entry.get("error")
        if error:
            lines.append(f"**Error:** `{error}`")

        sections.append("\n\n".join(lines))

    return "\n\n---\n\n".join(sections)


def format_trace_html(trace: dict[str, Any]) -> str:
    """Render ReAct reasoning steps as a collapsible ReAct-Agent HTML accordion."""
    steps = trace.get("steps") or []
    if not steps:
        return "<div class='welcome-sub'>No reasoning steps recorded.</div>"

    duration_total = float(trace.get("duration_seconds", 0.0) or 0.0)
    search_count = sum(1 for s in steps if s.get("action") == "search")
    step_blocks: list[str] = []

    for entry in steps:
        lines: list[str] = []
        thought = (entry.get("thought") or "").strip()
        if thought:
            lines.append(
                f"<div class='phase-line'><span class='phase-tag tag-thought'>Thought</span>"
                f"<span>{html.escape(thought)}</span></div>"
            )

        action = entry.get("action")
        action_input = entry.get("action_input")
        if action:
            arg = html.escape(str(action_input or ""))
            lines.append(
                f"<div class='phase-line'><span class='phase-tag tag-action'>Action</span>"
                f"<code>{html.escape(str(action))}({arg})</code></div>"
            )

        observation = entry.get("observation")
        if observation is not None:
            obs_text = html.escape(_truncate_text(str(observation)))
            lines.append(
                "<div class='phase-line'><span class='phase-tag tag-observe'>Observe</span></div>"
                f"<pre class='obs-box'>{obs_text}</pre>"
            )

        error = entry.get("error")
        if error:
            lines.append(
                f"<div class='phase-line'><span class='phase-tag tag-error'>Error</span>"
                f"<span>{html.escape(str(error))}</span></div>"
            )

        step_blocks.append(f"<div class='react-step'>{''.join(lines)}</div>")

    return (
        "<details class='thinking-accordion'>"
        "<summary>"
        "<span>Show thinking &amp; web actions</span>"
        f"<span class='thinking-meta'>· {len(steps)} steps · {search_count} searches · {duration_total:.2f}s</span>"
        "</summary>"
        f"<div class='thinking-body'>{''.join(step_blocks)}</div>"
        "</details>"
    )


def format_conversation_html(turns: list[dict[str, Any]]) -> str:
    """Render the full Gemini-style conversational stream."""
    if not turns:
        return (
            "<div class='chat-stream'>"
            "<div class='welcome-hero'>"
            "<h2 class='welcome-title'>What would you like to research?</h2>"
            "<p class='welcome-sub'>Ask a question below — I plan, search the live web, read pages, and compute answers step by step.</p>"
            "</div>"
            "</div>"
        )

    blocks: list[str] = []
    for turn in turns:
        q_html = html.escape(turn["question"])
        a_html = html.escape(turn["answer"]).replace("\n", "<br>")
        trace = turn.get("trace") or {}
        accordion_html = format_trace_html(trace)
        sources = extract_sources_from_trace(trace)
        chips_html = ""
        if sources:
            chip_links = "".join(
                f"<a class='source-chip' href='{html.escape(url)}' target='_blank' rel='noopener noreferrer'>"
                f"{html.escape(label)}</a>"
                for label, url in sources
            )
            chips_html = f"<div class='source-chips'>{chip_links}</div>"

        blocks.append(
            f"<div class='user-row'><div class='user-bubble'>{q_html}</div></div>"
            f"<div class='agent-row'>"
            f"<div class='agent-avatar'>R</div>"
            f"<div class='agent-stack'>"
            f"{accordion_html}"
            f"<div class='answer-prose'>{a_html}{chips_html}</div>"
            f"</div>"
            f"</div>"
        )

    return f"<div class='chat-stream'>{''.join(blocks)}</div>"


def format_status_summary(result: AgentResult, elapsed: float) -> str:
    """Format a concise one-line status summary for the UI."""
    trace_info = str(result.trace_path) if result.trace_path else "disabled"
    return (
        f"status={result.status} | "
        f"steps={result.steps_taken} | "
        f"elapsed={elapsed:.2f}s | "
        f"trace={trace_info}"
    )


def is_hf_space() -> bool:
    """Return True when running inside a Hugging Face Spaces container."""
    return bool((os.environ.get("SPACE_ID") or "").strip())


def resolve_server_name() -> str:
    """Resolve the bind host (``0.0.0.0`` on HF Spaces, ``127.0.0.1`` locally)."""
    explicit = (os.environ.get("GRADIO_SERVER_NAME") or "").strip()
    if explicit:
        return explicit
    return "0.0.0.0" if is_hf_space() else "127.0.0.1"


def resolve_ui_default_provider() -> str:
    """Resolve the default UI provider, preferring OpenRouter on HF Spaces."""
    raw_env = (os.environ.get("REACT_PROVIDER") or "").strip()
    if raw_env:
        return resolve_provider(None)
    if is_hf_space():
        return "openrouter"
    return resolve_provider(None)


def run_agent_query(
    question: str,
    provider: str = "ollama",
    model: str = "",
    max_steps: int = config.AGENT_MAX_STEPS,
    temperature: float = config.AGENT_TEMPERATURE,
    save_trace: bool = True,
    llm_fn: Callable[[str], str] | None = None,
    openrouter_api_key: str = "",
) -> tuple[str, str, str, dict[str, Any]]:
    """Run the ReAct agent on ``question`` and return formatted UI outputs."""
    clean_question = (question or "").strip()
    if not clean_question:
        return (
            "Please enter a question first.",
            "status=idle",
            format_trace_html({}),
            {},
        )

    try:
        resolved_provider = resolve_provider(provider)
        requested_model = (model or "").strip() or None
        resolved_model = resolve_model_name(resolved_provider, requested_model)
        clean_api_key = (openrouter_api_key or "").strip()
        if llm_fn is not None:
            resolved_llm = llm_fn
        elif resolved_provider == "openrouter" and clean_api_key:
            from src.main import build_openrouter_llm

            resolved_llm = build_openrouter_llm(
                model=resolved_model,
                temperature=float(temperature),
                api_key=clean_api_key,
            )
        else:
            resolved_llm = build_llm_fn(
                provider=resolved_provider,
                model=resolved_model,
                temperature=float(temperature),
            )
        controller = ReActController(
            llm_fn=resolved_llm,
            model=resolved_model,
            max_steps=int(max_steps),
            temperature=float(temperature),
            save_trace=bool(save_trace),
        )
        started = time.monotonic()
        result = controller.run(clean_question)
        elapsed = time.monotonic() - started
    except Exception as exc:
        err_trace = {"status": "error", "error": str(exc)}
        return (
            f"Error: {exc}",
            "status=error",
            format_trace_html(err_trace),
            err_trace,
        )

    return (
        result.answer,
        format_status_summary(result, elapsed),
        format_trace_html(result.trace),
        result.trace,
    )


def build_demo() -> Any:
    """Construct and return the Gemini-style Gradio ``Blocks`` app."""
    import gradio as gr

    default_provider = resolve_ui_default_provider()
    default_choices = get_model_choices(default_provider)
    default_model = _default_ui_model(default_provider)

    with gr.Blocks(title="ReAct-Agent") as demo:
        turns_state = gr.State([])
        history_state = gr.State([])
        sidebar_open_state = gr.State(True)

        with gr.Row():
            # Left Sidebar (collapsible)
            with gr.Column(
                scale=1,
                min_width=250,
                visible=True,
                elem_classes=["meridian-sidebar"],
            ) as sidebar_col:
                gr.HTML(
                    "<div class='brand-wordmark'>"
                    "<span class='brand-dot'></span>"
                    "<span>ReAct-Agent</span>"
                    "</div>"
                )
                new_chat_btn = gr.Button("+ New research", variant="secondary")

                provider_input = gr.Dropdown(
                    label="Provider",
                    choices=["ollama", "openrouter"],
                    value=default_provider,
                )
                model_input = gr.Dropdown(
                    label="Model (select or type name)",
                    choices=default_choices,
                    value=default_model,
                    allow_custom_value=True,
                    filterable=True,
                )
                api_key_input = gr.Textbox(
                    label="OpenRouter API Key (optional)",
                    type="password",
                    placeholder="Uses Space/env OPENROUTER_API_KEY if blank",
                    visible=(default_provider == "openrouter"),
                )
                max_steps_input = gr.Slider(
                    label="Max Steps",
                    minimum=1,
                    maximum=15,
                    step=1,
                    value=config.AGENT_MAX_STEPS,
                )
                temperature_input = gr.Slider(
                    label="Temperature",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.1,
                    value=config.AGENT_TEMPERATURE,
                )
                save_trace_input = gr.Checkbox(
                    label="Save JSON trace",
                    value=True,
                )
                recent_box = gr.Markdown("### Recent\n_No threads yet._")
                gr.HTML(
                    "<div class='sidebar-status-pill'>"
                    "<span class='sidebar-status-dot'></span>"
                    "<span>Live Web Search On</span>"
                    "</div>"
                )

            # Main Conversational Workspace
            with gr.Column(scale=4):
                with gr.Row():
                    toggle_sidebar_btn = gr.Button(
                        "☰",
                        variant="secondary",
                        scale=0,
                        min_width=46,
                    )
                    top_bar_html = gr.HTML(
                        f"<div class='top-bar'>"
                        f"<span class='top-pill'>{html.escape(default_model)} · {html.escape(default_provider)}</span>"
                        f"<span class='top-badge'>ReAct Web Agent</span>"
                        f"</div>"
                    )
                chat_html = gr.HTML(value=format_conversation_html([]))

                with gr.Column(elem_classes=["composer-wrap"]):
                    question_box = gr.Textbox(
                        show_label=False,
                        placeholder="Ask ReAct-Agent anything to research on the web...",
                        lines=2,
                    )
                    with gr.Row():
                        status_output = gr.Textbox(
                            show_label=False,
                            value="status=idle",
                            interactive=False,
                            scale=4,
                        )
                        submit_btn = gr.Button("Ask ↑", variant="primary", scale=1)

                gr.HTML(
                    "<div class='composer-caption'>"
                    "ReAct-Agent-TWR plans, searches the live web, reads pages, and shows its reasoning steps for every answer."
                    "</div>"
                )

                gr.Examples(
                    examples=[
                        ["What is (25 * 4) + 17?"],
                        ["What was the largest country in Africa by area in 2000?"],
                        ["Who directed Inception and what year was it released?"],
                    ],
                    inputs=[question_box],
                )

                with gr.Accordion("Raw JSON Trace (latest run)", open=False):
                    trace_json_output = gr.JSON(value={})

        def _on_provider_or_model_change(provider: str, model: str | None) -> tuple[Any, str]:
            choices = get_model_choices(provider)
            selected = (model or "").strip()
            if not selected or selected not in choices:
                selected = _default_ui_model(provider)
            bar = (
                f"<div class='top-bar'>"
                f"<span class='top-pill'>{html.escape(selected)} · {html.escape(provider)}</span>"
                f"<span class='top-badge'>ReAct Web Agent</span>"
                f"</div>"
            )
            return gr.Dropdown(choices=choices, value=selected), bar

        def _on_provider_change(provider: str) -> tuple[Any, str, Any]:
            choices = get_model_choices(provider)
            selected = _default_ui_model(provider)
            bar = (
                f"<div class='top-bar'>"
                f"<span class='top-pill'>{html.escape(selected)} · {html.escape(provider)}</span>"
                f"<span class='top-badge'>ReAct Web Agent</span>"
                f"</div>"
            )
            return (
                gr.Dropdown(choices=choices, value=selected),
                bar,
                gr.Textbox(visible=(provider == "openrouter")),
            )

        def _on_model_change(provider: str, model: str | None) -> str:
            selected = (model or "").strip() or _default_ui_model(provider)
            return (
                f"<div class='top-bar'>"
                f"<span class='top-pill'>{html.escape(selected)} · {html.escape(provider)}</span>"
                f"<span class='top-badge'>ReAct Web Agent</span>"
                f"</div>"
            )

        def _submit_turn(
            question: str,
            provider: str,
            model: str,
            openrouter_api_key: str,
            max_steps: int,
            temperature: float,
            save_trace: bool,
            turns: list[dict[str, Any]],
            recent: list[str],
        ) -> tuple[str, str, str, dict[str, Any], list[dict[str, Any]], list[str], str]:
            clean = (question or "").strip()
            if not clean:
                return (
                    "",
                    format_conversation_html(turns),
                    "status=idle",
                    {},
                    turns,
                    recent,
                    _format_recent_md(recent),
                )

            answer, status, _, trace = run_agent_query(
                question=clean,
                provider=provider,
                model=model,
                max_steps=max_steps,
                temperature=temperature,
                save_trace=save_trace,
                openrouter_api_key=openrouter_api_key,
            )
            updated_turns = [*turns, {"question": clean, "answer": answer, "trace": trace}]
            updated_recent = [clean, *[q for q in recent if q != clean]][:8]
            return (
                "",
                format_conversation_html(updated_turns),
                status,
                trace,
                updated_turns,
                updated_recent,
                _format_recent_md(updated_recent),
            )

        def _format_recent_md(recent: list[str]) -> str:
            if not recent:
                return "### Recent\n_No threads yet._"
            items = "\n".join(f"- {q[:48]}{'…' if len(q) > 48 else ''}" for q in recent)
            return f"### Recent\n{items}"

        def _reset_chat() -> tuple[str, str, str, dict[str, Any], list[dict[str, Any]]]:
            return "", format_conversation_html([]), "status=idle", {}, []

        def _toggle_sidebar(is_open: bool) -> tuple[bool, Any]:
            next_state = not bool(is_open)
            return next_state, gr.Column(visible=next_state)

        toggle_sidebar_btn.click(
            fn=_toggle_sidebar,
            inputs=[sidebar_open_state],
            outputs=[sidebar_open_state, sidebar_col],
        )

        provider_input.change(
            fn=_on_provider_change,
            inputs=[provider_input],
            outputs=[model_input, top_bar_html, api_key_input],
        )
        model_input.change(
            fn=_on_model_change,
            inputs=[provider_input, model_input],
            outputs=[top_bar_html],
        )

        submit_inputs = [
            question_box,
            provider_input,
            model_input,
            api_key_input,
            max_steps_input,
            temperature_input,
            save_trace_input,
            turns_state,
            history_state,
        ]
        submit_outputs = [
            question_box,
            chat_html,
            status_output,
            trace_json_output,
            turns_state,
            history_state,
            recent_box,
        ]

        submit_btn.click(fn=_submit_turn, inputs=submit_inputs, outputs=submit_outputs)
        question_box.submit(fn=_submit_turn, inputs=submit_inputs, outputs=submit_outputs)
        new_chat_btn.click(
            fn=_reset_chat,
            inputs=[],
            outputs=[
                question_box,
                chat_html,
                status_output,
                trace_json_output,
                turns_state,
            ],
        )

        if _spaces is not None:
            zerogpu_noop_btn = gr.Button("zerogpu_noop", visible=False)

            @_spaces.GPU(duration=1)
            def _zerogpu_noop() -> None:
                """No-op ZeroGPU handler required on free ZeroGPU Spaces."""
                return None

            zerogpu_noop_btn.click(fn=_zerogpu_noop, inputs=[], outputs=[])

    return demo


def main(demo: Any | None = None) -> None:
    """Launch the Gemini-style ReAct-Agent Gradio web app."""
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    server_name = resolve_server_name()
    active_demo = demo if demo is not None else build_demo()
    active_demo.launch(server_name=server_name, server_port=port, css=CUSTOM_CSS)


if __name__ == "__main__":
    main()
