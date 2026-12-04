"""Unit and integration tests for src/memory.py and --memory CLI integration."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src.agent import ReActController, react
from src.main import main as cli_main
from src.memory import (
    LEXICAL_BACKEND,
    LEXICAL_MODEL_NAME,
    OLLAMA_BACKEND,
    MemoryEmbeddingError,
    VectorMemoryStore,
    format_memory_context,
    index_traces,
    lexical_embed,
    main as memory_cli_main,
    ollama_embed,
    resolve_embed_model,
)
from src.prompts import build_react_prompt, split_react_messages
from src.tools.registry import ToolRegistry


def _install_fake_ollama(
    monkeypatch: pytest.MonkeyPatch,
    embed_fn,
    installed_models: list[str] | None = None,
) -> None:
    models = [{"model": name} for name in (installed_models or ["llama3:latest"])]
    fake_mod = SimpleNamespace(
        embed=embed_fn,
        list=lambda: {"models": models},
    )
    monkeypatch.setitem(sys.modules, "ollama", fake_mod)


def test_resolve_embed_model_prefers_env_and_dedicated_embed_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OLLAMA_EMBED_MODEL", raising=False)
    _install_fake_ollama(
        monkeypatch,
        embed_fn=lambda **_: {"embeddings": []},
        installed_models=["llama3:latest", "nomic-embed-text:latest"],
    )
    assert resolve_embed_model() == "nomic-embed-text:latest"

    _install_fake_ollama(
        monkeypatch,
        embed_fn=lambda **_: {"embeddings": []},
        installed_models=["mistral:latest", "llama3:latest"],
    )
    assert resolve_embed_model() == "llama3:latest"

    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large")
    assert resolve_embed_model() == "mxbai-embed-large"
    assert resolve_embed_model("explicit-model") == "explicit-model"


def test_ollama_embed_normalizes_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, list[str]]] = []

    def fake_embed(*, model: str, input):
        calls.append((model, list(input)))
        return SimpleNamespace(embeddings=[[3.0, 4.0], [0.0, 5.0]])

    _install_fake_ollama(monkeypatch, fake_embed)
    vecs = ollama_embed(["q1", "q2"], model="nomic-embed-text")
    assert calls == [("nomic-embed-text", ["q1", "q2"])]
    assert vecs[0] == pytest.approx([0.6, 0.8], abs=1e-6)
    assert vecs[1] == pytest.approx([0.0, 1.0], abs=1e-6)

    def broken_embed(*, model: str, input):
        raise RuntimeError("status code: 501")

    _install_fake_ollama(monkeypatch, broken_embed)
    with pytest.raises(MemoryEmbeddingError, match="501"):
        ollama_embed(["q1"], model="llama3:latest")


def test_vector_memory_store_persistence_ranking_and_space_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "memory" / "queries.db"

    def topic_embed(*, model: str, input):
        out = []
        for text in input:
            low = text.lower()
            if "python" in low:
                out.append([1.0, 0.0, 0.0])
            elif "fifa" in low or "world cup" in low:
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return {"embeddings": out}

    _install_fake_ollama(monkeypatch, topic_embed)

    with VectorMemoryStore(db_path=db_file, embed_model="llama3:latest", embed_backend="ollama") as store:
        store.add(
            "On what exact date was Python 3.15.0 officially released?",
            "October 9, 2026.",
            model="llama3",
            tools_used=("search",),
            created_at="2026-12-01T10:00:00+00:00",
        )
        store.add(
            "Who won the 2026 FIFA World Cup?",
            "Spain won 1-0 against Argentina.",
            model="llama3",
            tools_used=("search", "read"),
            created_at="2026-12-02T10:00:00+00:00",
        )
        # Older entry for same question must not overwrite newer entry.
        store.add(
            "Who won the 2026 FIFA World Cup?",
            "Stale old answer",
            created_at="2026-11-01T10:00:00+00:00",
        )
        assert store.count() == 2

    # Reopen persisted SQLite DB and also store a lexical entry in a separate vector space.
    with VectorMemoryStore(db_path=db_file, embed_model="llama3:latest", embed_backend="ollama") as reopened:
        matches = reopened.search("When was Python 3.15 released?", top_k=2, min_score=0.5)
        assert len(matches) == 1
        assert matches[0].answer == "October 9, 2026."
        assert matches[0].tools_used == ("search",)
        assert matches[0].score == pytest.approx(1.0, abs=1e-5)

        exact_excluded = reopened.search(
            "On what exact date was Python 3.15.0 officially released?",
            exclude_exact=True,
            min_score=0.5,
        )
        assert exact_excluded == []

    with VectorMemoryStore(db_path=db_file, embed_backend="lexical") as lex_store:
        lex_store.add("Lexical only question", "Lexical only answer")
        # Lexical search must ignore the 3-dim Ollama rows and match only lexical rows.
        lex_hits = lex_store.search("Lexical only question", min_score=0.5)
        assert len(lex_hits) == 1
        assert lex_hits[0].embed_backend == LEXICAL_BACKEND
        assert lex_store.count() == 3
        assert lex_store.count(embed_backend=OLLAMA_BACKEND) == 2
        assert lex_store.count(embed_backend=LEXICAL_BACKEND) == 1


def test_auto_backend_falls_back_to_lexical_when_ollama_returns_501(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_calls = 0

    def failing_embed(*, model: str, input):
        nonlocal embed_calls
        embed_calls += 1
        raise RuntimeError("This server does not support embeddings (status code: 501)")

    _install_fake_ollama(monkeypatch, failing_embed)

    with VectorMemoryStore(
        db_path=tmp_path / "mem.db",
        embed_model="llama3:latest",
        embed_backend="auto",
    ) as store:
        entry = store.add(
            "On what exact date was Python 3.15.0 officially released?",
            "October 9, 2026.",
        )
        assert entry is not None
        assert entry.embed_backend == LEXICAL_BACKEND
        assert entry.embed_model == LEXICAL_MODEL_NAME
        assert store.last_warning is not None
        assert "501" in store.last_warning

        # Subsequent calls reuse fallback directly without spamming failing HTTP calls.
        hits = store.search("When was Python 3.15.0 released?", top_k=1)
        assert embed_calls == 1
        assert len(hits) == 1
        assert hits[0].answer == "October 9, 2026."


def test_lexical_embed_ranks_related_queries_above_unrelated_queries() -> None:
    vecs = lexical_embed(
        [
            "When was Python 3.15.0 released?",
            "On what exact date was Python 3.15.0 officially released?",
            "Who won the 2026 FIFA World Cup final?",
        ]
    )
    sim_related = sum(a * b for a, b in zip(vecs[0], vecs[1]))
    sim_unrelated = sum(a * b for a, b in zip(vecs[0], vecs[2]))
    assert sim_related > 0.45
    assert sim_related > sim_unrelated * 2


def test_index_traces_recursive_filtering_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_root = tmp_path / "traces"
    nested = trace_root / "ollama_llama3"
    nested.mkdir(parents=True)

    (trace_root / "trace_ok_1.json").write_text(
        json.dumps(
            {
                "run_id": "aaa11111",
                "question": "On what date was Python 3.15.0 released?",
                "model": "llama3",
                "status": "success",
                "final_answer": "October 9, 2026.",
                "finished_at": "2026-12-01T10:00:00+00:00",
                "steps": [
                    {"step": 1, "action": "search"},
                    {"step": 2, "action": "Finish"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (nested / "trace_ok_2.json").write_text(
        json.dumps(
            {
                "run_id": "bbb22222",
                "question": "Who won the 2026 FIFA World Cup?",
                "model": "llama3",
                "status": "success",
                "final_answer": "Spain won 1-0.",
                "finished_at": "2026-12-02T10:00:00+00:00",
                "steps": [{"step": 1, "action": "search"}, {"step": 2, "action": "read"}],
            }
        ),
        encoding="utf-8",
    )
    (nested / "trace_failed.json").write_text(
        json.dumps(
            {
                "run_id": "ccc33333",
                "question": "Unfinished question?",
                "model": "llama3",
                "status": "max_steps_reached",
                "final_answer": "Max steps reached.",
                "finished_at": "2026-12-03T10:00:00+00:00",
                "steps": [],
            }
        ),
        encoding="utf-8",
    )
    (trace_root / "trace_corrupt.json").write_text("{not valid json", encoding="utf-8")

    embed_batches: list[list[str]] = []

    def fake_embed(*, model: str, input):
        embed_batches.append(list(input))
        return {"embeddings": [[float(i + 1), 1.0] for i, _ in enumerate(input)]}

    _install_fake_ollama(monkeypatch, fake_embed)
    db_file = tmp_path / "queries.db"

    stats1 = index_traces(trace_root, db_path=db_file, embed_model="llama3:latest", embed_backend="ollama")
    assert stats1.scanned == 4
    assert stats1.indexed == 2
    assert stats1.skipped_status == 1
    assert stats1.errors == 1
    assert stats1.embed_backend == OLLAMA_BACKEND
    assert len(embed_batches) == 1

    # Second run is idempotent and makes zero additional embedding calls.
    stats2 = index_traces(trace_root, db_path=db_file, embed_model="llama3:latest", embed_backend="ollama")
    assert stats2.indexed == 0
    assert stats2.skipped_existing == 2
    assert len(embed_batches) == 1


def test_build_react_prompt_places_memory_in_user_section_only() -> None:
    plain = build_react_prompt("Who built Python?")
    assert "Past similar queries:" not in plain

    with_mem = build_react_prompt(
        "When was Python 3.15 released?",
        memory_context="- [2026-12-03 | match=0.90] Q: Python 3.15.0 release? -> A: Oct 9, 2026.",
    )
    messages = split_react_messages(with_mem)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "Past similar queries:" not in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "Past similar queries:" in messages[1]["content"]
    assert messages[1]["content"].endswith("Question: When was Python 3.15 released?\n")


def test_react_controller_retrieves_and_persists_only_successful_runs(
    tmp_path: Path,
) -> None:
    store = VectorMemoryStore(
        db_path=tmp_path / "mem.db",
        embed_backend="lexical",
    )
    store.add(
        "On what exact date was Python 3.15.0 officially released?",
        "Python 3.15.0 was officially released on October 9, 2026.",
        tools_used=("search",),
        created_at="2026-12-03T18:01:39+00:00",
    )

    seen_prompts: list[str] = []
    events: list[dict[str, object]] = []
    registry = ToolRegistry()

    def llm_success(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "Thought: I now know the final answer.\nFinal Answer: October 9, 2026."

    res = react(
        "When was Python 3.15.0 officially released?",
        llm_fn=llm_success,
        registry=registry,
        save_trace=False,
        memory=store,
        on_event=events.append,
    )
    assert res.status == "success"
    assert "Past similar queries:" in seen_prompts[0]
    assert "October 9, 2026." in seen_prompts[0]
    assert store.count() == 2
    assert any(ev.get("event") == "memory_retrieved" and ev.get("count") == 1 for ev in events)
    assert any(ev.get("event") == "memory_saved" for ev in events)

    # Failed / max_steps_reached runs must NOT be written to memory.
    fail_res = react(
        "Will this fail at max steps?",
        llm_fn=lambda _: "unparseable output",
        registry=registry,
        max_steps=1,
        save_trace=False,
        memory=store,
    )
    assert fail_res.status == "max_steps_reached"
    assert store.count() == 2
    store.close()

    with pytest.raises(ValueError, match="memory_top_k"):
        ReActController(llm_fn=lambda _: "Final Answer: x", memory_top_k=True)  # type: ignore[arg-type]


def test_format_memory_context_respects_budget() -> None:
    with VectorMemoryStore(db_path=":memory:", embed_backend="lexical") as store:
        store.add("Short question?", "A" * 500, tools_used=("search", "read"))
        entries = store.search("Short question?", top_k=1)
    formatted = format_memory_context(entries, max_chars=260)
    assert len(formatted) <= 260
    assert "Q: Short question?" in formatted


def test_cli_memory_and_index_traces_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    (trace_dir / "trace_sample.json").write_text(
        json.dumps(
            {
                "run_id": "abc12345",
                "question": "Who won the 2026 FIFA World Cup?",
                "model": "llama3",
                "status": "success",
                "final_answer": "Spain won the 2026 FIFA World Cup.",
                "finished_at": "2026-12-02T18:43:22+00:00",
                "steps": [{"step": 1, "action": "search"}],
            }
        ),
        encoding="utf-8",
    )
    db_file = tmp_path / "memory" / "queries.db"

    # Simulate Ollama server without embeddings (501) in --memory-backend auto.
    _install_fake_ollama(
        monkeypatch,
        embed_fn=lambda **_: (_ for _ in ()).throw(RuntimeError("status code: 501")),
    )

    idx_out = io.StringIO()
    idx_code = cli_main(
        [
            "--index-traces",
            "--trace-dir",
            str(trace_dir),
            "--memory-db",
            str(db_file),
            "--no-color",
        ],
        stdout=idx_out,
    )
    assert idx_code == 0
    assert "[memory warning:" in idx_out.getvalue()
    assert "[memory: indexed 1 trace(s)" in idx_out.getvalue()

    seen_prompts: list[str] = []
    run_out = io.StringIO()
    run_code = cli_main(
        [
            "--memory",
            "--memory-db",
            str(db_file),
            "--memory-backend",
            "lexical",
            "--no-trace",
            "--no-color",
            "Who won the 2026 FIFA World Cup final?",
        ],
        llm_fn=lambda p: seen_prompts.append(p) or "Thought: Done.\nFinal Answer: Spain.",
        registry=ToolRegistry(),
        stdout=run_out,
    )
    assert run_code == 0
    assert "Past similar queries:" in seen_prompts[0]
    assert "Spain won the 2026 FIFA World Cup." in seen_prompts[0]
    assert "[memory: retrieved 1 past query(s)" in run_out.getvalue()
    assert "[memory: saved run" in run_out.getvalue()

    # Verify standalone src.memory CLI search subcommand works on the created DB.
    assert (
        memory_cli_main(
            ["search", "--db", str(db_file), "--backend", "lexical", "2026 FIFA World Cup"]
        )
        == 0
    )
