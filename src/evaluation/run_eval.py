"""Batch evaluation runner over data/questions.csv with trace saving and resume."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dotenv import load_dotenv

from src import config
from src.agent import AgentResult, ReActController
from src.evaluation.metrics import (
    compute_summary_metrics,
    suggest_error_category,
    token_f1,
)
from src.main import build_llm_fn, resolve_model_name, resolve_provider
from src.tools.registry import ToolRegistry

DEFAULT_DATASET_PATH = Path("data/questions.csv")
DEFAULT_RESULTS_DIR = Path("reports/results")
DEFAULT_TRACES_ROOT = Path("traces")

RAW_CSV_FIELDNAMES: tuple[str, ...] = (
    "id",
    "type",
    "tool_focus",
    "question",
    "expected_answer",
    "provider",
    "model",
    "status",
    "predicted_answer",
    "steps_taken",
    "duration_seconds",
    "tools_used",
    "tool_error_count",
    "parse_error_count",
    "token_f1",
    "trace_path",
    "manual_correct",
    "reasoning_score",
    "error_category",
    "verification_notes",
)


@dataclass(frozen=True)
class QuestionRecord:
    """Single benchmark question loaded from ``data/questions.csv``."""

    id: str
    question: str
    qtype: str
    expected_answer: str
    tool_focus: str


def load_questions(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> list[QuestionRecord]:
    """Load benchmark questions from CSV."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records: list[QuestionRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            qid = (row.get("id") or "").strip()
            question = (row.get("question") or "").strip()
            if not qid or not question:
                continue
            records.append(
                QuestionRecord(
                    id=qid,
                    question=question,
                    qtype=(row.get("type") or "").strip(),
                    expected_answer=(row.get("expected_answer") or "").strip(),
                    tool_focus=(row.get("tool_focus") or "").strip(),
                )
            )
    return records


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "ratelimit" in name or "429" in msg or "rate limit" in msg or "rate-limited" in msg


def wrap_llm_with_rate_limit_retries(
    llm_fn: Callable[[str], str],
    *,
    max_retries: int = 3,
    base_delay: float = 5.0,
) -> Callable[[str], str]:
    """Retry transient 429 rate-limit errors with exponential backoff."""

    def _wrapped(prompt: str) -> str:
        for attempt in range(max_retries + 1):
            try:
                return llm_fn(prompt)
            except Exception as exc:
                if not _is_rate_limit_error(exc) or attempt >= max_retries:
                    raise
                delay = base_delay * (2**attempt)
                print(
                    f"  [rate-limit retry {attempt + 1}/{max_retries} in {delay:.0f}s: {exc}]",
                    flush=True,
                )
                time.sleep(delay)
        raise RuntimeError("Unreachable retry loop")  # pragma: no cover

    return _wrapped


def _summarize_trace_row(
    record: QuestionRecord,
    result: AgentResult,
    *,
    provider: str,
    model: str,
) -> dict[str, Any]:
    steps = result.trace.get("steps") or []
    tools_used = [
        str(step.get("action"))
        for step in steps
        if step.get("action") and str(step.get("action")).lower() != "finish"
    ]
    parse_errors = sum(
        1 for step in steps if step.get("action") is None and step.get("error")
    )
    tool_errors = sum(
        1 for step in steps if step.get("action") is not None and step.get("error")
    )
    duration = result.trace.get("duration_seconds", 0.0)
    predicted = result.answer if result.status == "success" else ""
    f1 = token_f1(predicted, record.expected_answer) if predicted else 0.0

    return {
        "id": record.id,
        "type": record.qtype,
        "tool_focus": record.tool_focus,
        "question": record.question,
        "expected_answer": record.expected_answer,
        "provider": provider,
        "model": model,
        "status": result.status,
        "predicted_answer": result.answer,
        "steps_taken": result.steps_taken,
        "duration_seconds": duration,
        "tools_used": ",".join(tools_used),
        "tool_error_count": tool_errors,
        "parse_error_count": parse_errors,
        "token_f1": f1,
        "trace_path": str(result.trace_path) if result.trace_path else "",
        "manual_correct": "",
        "reasoning_score": "",
        "error_category": suggest_error_category(result.trace),
        "verification_notes": "",
    }


def _load_existing_rows(csv_path: Path) -> dict[str, dict[str, Any]]:
    if not csv_path.exists():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            qid = (row.get("id") or "").strip()
            if qid:
                existing[qid] = dict(row)
    return existing


def _write_rows_csv(csv_path: Path, rows: Sequence[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in RAW_CSV_FIELDNAMES})


def sanitize_tag(value: str) -> str:
    """Convert a model/provider label into a filesystem-safe slug."""
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value).strip("_")


def run_evaluation(
    *,
    provider: str,
    model: str | None = None,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    trace_dir: str | Path | None = None,
    run_tag: str | None = None,
    max_steps: int = config.AGENT_MAX_STEPS,
    temperature: float = config.AGENT_TEMPERATURE,
    delay_seconds: float = 0.0,
    resume: bool = True,
    limit: int | None = None,
    llm_fn: Callable[[str], str] | None = None,
    registry: ToolRegistry | None = None,
    rate_limit_retries: int = 3,
    rate_limit_base_delay: float = 5.0,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Run ``data/questions.csv`` and write incremental raw CSV, summary JSON, and traces."""
    resolved_provider = resolve_provider(provider)
    resolved_model = resolve_model_name(resolved_provider, model)
    tag = run_tag or sanitize_tag(f"{resolved_provider}_{resolved_model}")

    results_root = Path(results_dir)
    csv_path = results_root / f"{tag}_raw.csv"
    summary_path = results_root / f"{tag}_summary.json"
    effective_trace_dir = (
        Path(trace_dir) if trace_dir is not None else DEFAULT_TRACES_ROOT / tag
    )

    records = load_questions(dataset_path)
    if limit is not None:
        records = records[:limit]

    existing_by_id = _load_existing_rows(csv_path) if resume else {}
    rows_by_id: dict[str, dict[str, Any]] = dict(existing_by_id)

    effective_llm = llm_fn
    if effective_llm is None:
        built = build_llm_fn(
            provider=resolved_provider,
            model=resolved_model,
            temperature=temperature,
            stop=config.AGENT_STOP_SEQUENCES,
        )
        if built is not None:
            effective_llm = wrap_llm_with_rate_limit_retries(
                built,
                max_retries=rate_limit_retries,
                base_delay=rate_limit_base_delay,
            )

    controller = ReActController(
        llm_fn=effective_llm,
        registry=registry,
        model=resolved_model,
        max_steps=max_steps,
        temperature=temperature,
        trace_dir=effective_trace_dir,
        save_trace=True,
        stop=config.AGENT_STOP_SEQUENCES,
    )

    for idx, record in enumerate(records, start=1):
        prev = rows_by_id.get(record.id)
        if resume and prev is not None and prev.get("status") != "error":
            print(
                f"[{idx}/{len(records)}] {record.id} skipped (cached status={prev.get('status')})",
                flush=True,
            )
            continue

        print(f"[{idx}/{len(records)}] {record.id} ({record.qtype}): {record.question}", flush=True)
        result = controller.run(record.question)
        row = _summarize_trace_row(
            record,
            result,
            provider=resolved_provider,
            model=controller.model,
        )
        rows_by_id[record.id] = row

        ordered_rows = [rows_by_id[r.id] for r in records if r.id in rows_by_id]
        _write_rows_csv(csv_path, ordered_rows)
        print(
            f"  -> status={result.status} steps={result.steps_taken} "
            f"time={row['duration_seconds']}s f1={row['token_f1']} "
            f"ans={str(result.answer)[:90]!r}",
            flush=True,
        )

        if delay_seconds > 0 and idx < len(records):
            time.sleep(delay_seconds)

    final_rows = [rows_by_id[r.id] for r in records if r.id in rows_by_id]
    _write_rows_csv(csv_path, final_rows)

    summary = {
        "provider": resolved_provider,
        "model": controller.model,
        "run_tag": tag,
        "csv_path": str(csv_path),
        "trace_dir": str(effective_trace_dir),
        "metrics": compute_summary_metrics(final_rows),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv_path, summary_path, final_rows


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for batch evaluation."""
    parser = argparse.ArgumentParser(
        prog="python -m src.evaluation.run_eval",
        description="Run benchmark questions from data/questions.csv and save traces & CSVs.",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "openrouter"),
        default=None,
        help="LLM backend provider (defaults to REACT_PROVIDER or ollama).",
    )
    parser.add_argument("--model", default=None, help="Explicit model slug/name.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--trace-dir", default=None)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--max-steps", type=int, default=config.AGENT_MAX_STEPS)
    parser.add_argument("--temperature", type=float, default=config.AGENT_TEMPERATURE)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rate-limit-retries", type=int, default=3)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``src.evaluation.run_eval``."""
    load_dotenv()
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    provider = resolve_provider(args.provider)
    csv_path, summary_path, rows = run_evaluation(
        provider=provider,
        model=args.model,
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        trace_dir=args.trace_dir,
        run_tag=args.run_tag,
        max_steps=args.max_steps,
        temperature=args.temperature,
        delay_seconds=args.delay,
        resume=not args.no_resume,
        limit=args.limit,
        rate_limit_retries=args.rate_limit_retries,
    )
    print(f"\nSaved {len(rows)} rows to {csv_path} and summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
