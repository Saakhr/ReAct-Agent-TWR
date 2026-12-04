"""Zero-dependency SQLite vector memory for ReAct-Agent-TWR past queries.

Stores past ``(question, answer, tools_used, trace_path)`` records in SQLite
alongside normalized float32 embedding vectors. Primary embeddings use
``ollama.embed()``; when ``embed_backend="auto"`` encounters an Ollama server
without embedding support (e.g., HTTP 501) or an unreachable Ollama daemon, it
logs a warning and falls back to a deterministic feature-hashed vector embedder
so vector similarity search remains functional with zero extra dependencies.
"""

from __future__ import annotations

import argparse
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import operator
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

from src import config

logger = logging.getLogger(__name__)

LEXICAL_BACKEND = "lexical"
LEXICAL_MODEL_NAME = "lexical-hash-v1"
OLLAMA_BACKEND = "ollama"
CUSTOM_BACKEND = "custom"

_SUPPORTED_BACKENDS: tuple[str, ...] = ("auto", OLLAMA_BACKEND, LEXICAL_BACKEND)
_KNOWN_EMBED_MODEL_PREFIXES: tuple[str, ...] = (
    "nomic-embed-text",
    "mxbai-embed-large",
    "all-minilm",
    "snowflake-arctic-embed",
    "bge-",
    "embeddinggemma",
    "qwen3-embedding",
)
_LEXICAL_DIMS = 1024
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "with",
    }
)


class VectorMemoryError(Exception):
    """Base exception for vector memory errors."""


class MemoryEmbeddingError(VectorMemoryError):
    """Raised when embedding generation fails."""


@dataclass(frozen=True)
class MemoryEntry:
    """Single retrieved or stored query-answer record."""

    id: int
    question: str
    answer: str
    model: str
    tools_used: tuple[str, ...]
    trace_path: str | None
    run_id: str | None
    created_at: str
    embed_backend: str
    embed_model: str
    score: float


@dataclass(frozen=True)
class IndexStats:
    """Summary counters returned by :func:`index_traces`."""

    scanned: int
    indexed: int
    skipped_status: int
    skipped_invalid: int
    skipped_existing: int
    errors: int
    embed_backend: str
    embed_model: str


def _normalize_question(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    values = [float(v) for v in vector]
    if not values:
        raise MemoryEmbeddingError("Embedding vector must not be empty.")
    if not all(math.isfinite(v) for v in values):
        raise MemoryEmbeddingError("Embedding vector contains non-finite values.")
    norm_sq = math.fsum(v * v for v in values)
    if norm_sq <= 0.0:
        return [0.0] * len(values)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [v * inv_norm for v in values]


def _pack_vector(vector: Sequence[float]) -> bytes:
    arr = array("f", vector)
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> array:
    arr = array("f")
    arr.frombytes(blob)
    return arr


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    return float(sum(map(operator.mul, vec_a, vec_b)))


def _hash_feature(feature: str, dims: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dims
    sign = 1.0 if ((val >> 16) & 1) else -1.0
    return idx, sign


def lexical_embed(
    texts: Sequence[str],
    *,
    dims: int = _LEXICAL_DIMS,
) -> list[list[float]]:
    """Compute zero-dependency normalized feature-hashed vectors for ``texts``."""
    if dims < 16:
        raise ValueError(f"dims must be >= 16, got {dims}.")

    vectors: list[list[float]] = []
    for text in texts:
        buckets = [0.0] * dims
        tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", str(text).lower())
        content_tokens = [tok for tok in tokens if tok not in _STOP_WORDS]

        for tok in tokens:
            weight = 0.2 if tok in _STOP_WORDS else 1.5
            idx, sign = _hash_feature(f"w:{tok}", dims)
            buckets[idx] += sign * weight

        for prev, curr in zip(content_tokens, content_tokens[1:]):
            idx, sign = _hash_feature(f"b:{prev}_{curr}", dims)
            buckets[idx] += sign * 1.2

        for tok in content_tokens:
            if len(tok) < 3:
                continue
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) < n:
                    continue
                for start in range(len(padded) - n + 1):
                    gram = padded[start : start + n]
                    idx, sign = _hash_feature(f"c{n}:{gram}", dims)
                    buckets[idx] += sign * 0.4

        vectors.append(_l2_normalize(buckets))

    return vectors


def _extract_ollama_model_names(list_response: Any) -> list[str]:
    raw_models = (
        list_response.get("models")
        if isinstance(list_response, dict)
        else getattr(list_response, "models", None)
    )
    if not raw_models:
        return []
    names: list[str] = []
    for item in raw_models:
        name = (
            item.get("model") or item.get("name")
            if isinstance(item, dict)
            else getattr(item, "model", None) or getattr(item, "name", None)
        )
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def resolve_embed_model(preferred: str | None = None) -> str:
    """Resolve the Ollama embedding model from explicit arg, env, config, or installed models."""
    if preferred and preferred.strip():
        return preferred.strip()

    env_model = (os.environ.get("OLLAMA_EMBED_MODEL") or "").strip()
    if env_model:
        return env_model

    if config.MEMORY_EMBED_MODEL.strip():
        return config.MEMORY_EMBED_MODEL.strip()

    installed: list[str] = []
    try:
        import ollama

        installed = _extract_ollama_model_names(ollama.list())
    except Exception:
        installed = []

    for prefix in _KNOWN_EMBED_MODEL_PREFIXES:
        for name in installed:
            if name.lower().startswith(prefix):
                return name

    default_base = config.AGENT_DEFAULT_MODEL.strip().lower().split(":", 1)[0]
    for exact in (config.AGENT_DEFAULT_MODEL.lower(), f"{default_base}:latest", default_base):
        for name in installed:
            if name.lower() == exact:
                return name
    for name in installed:
        if name.lower().startswith(f"{default_base}:"):
            return name

    return config.AGENT_DEFAULT_MODEL


def ollama_embed(
    texts: Sequence[str],
    *,
    model: str,
) -> list[list[float]]:
    """Embed ``texts`` using ``ollama.embed`` and return L2-normalized vectors."""
    text_list = [str(item) for item in texts]
    if not text_list:
        return []

    try:
        import ollama
    except ImportError as exc:
        raise MemoryEmbeddingError(
            "The 'ollama' package is required for Ollama embeddings."
        ) from exc

    try:
        response = ollama.embed(model=model, input=text_list)
    except Exception as exc:
        raise MemoryEmbeddingError(
            f"ollama.embed failed for model '{model}': {exc}"
        ) from exc

    raw_embeddings = (
        response.get("embeddings")
        if isinstance(response, dict)
        else getattr(response, "embeddings", None)
    )
    if raw_embeddings is None or len(raw_embeddings) != len(text_list):
        got = 0 if raw_embeddings is None else len(raw_embeddings)
        raise MemoryEmbeddingError(
            f"ollama.embed returned {got} embeddings for {len(text_list)} inputs."
        )

    return [_l2_normalize(vec) for vec in raw_embeddings]


def format_memory_context(
    entries: Sequence[MemoryEntry],
    *,
    max_chars: int = config.MEMORY_MAX_CONTEXT_CHARS,
) -> str:
    """Format retrieved :class:`MemoryEntry` records into a compact prompt block."""
    if not entries or max_chars <= 0:
        return ""

    blocks: list[str] = []
    used = 0
    for entry in entries:
        stamp = entry.created_at[:10] if entry.created_at else "unknown"
        clean_q = " ".join(entry.question.split())
        clean_a = " ".join(entry.answer.split())
        if len(clean_a) > 220:
            clean_a = clean_a[:217].rstrip() + "..."
        block = f"- [{stamp} | match={entry.score:.2f}] Q: {clean_q} -> A: {clean_a}"
        separator_len = 1 if blocks else 0
        if used + separator_len + len(block) > max_chars:
            if not blocks:
                remaining = max_chars - 3
                if remaining > 0:
                    blocks.append(block[:remaining].rstrip() + "...")
            break
        blocks.append(block)
        used += separator_len + len(block)

    return "\n".join(blocks)


class VectorMemoryStore:
    """SQLite-backed vector store for past ReAct queries and answers."""

    def __init__(
        self,
        db_path: str | Path = config.MEMORY_DB_PATH,
        *,
        embed_model: str | None = None,
        embed_backend: str = "auto",
        embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
        max_candidates: int = config.MEMORY_MAX_CANDIDATES,
    ) -> None:
        normalized_backend = embed_backend.strip().lower()
        if normalized_backend not in _SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported embed_backend '{embed_backend}'. "
                "Choose 'auto', 'ollama', or 'lexical'."
            )
        if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
            raise ValueError(
                f"max_candidates must be a positive integer, got {max_candidates!r}."
            )

        self.db_path: str | Path = ":memory:" if str(db_path) == ":memory:" else Path(db_path)
        self.embed_backend: str = normalized_backend
        self.embed_model: str = (
            embed_model.strip()
            if embed_model and embed_model.strip()
            else (
                LEXICAL_MODEL_NAME
                if normalized_backend == LEXICAL_BACKEND
                else resolve_embed_model()
            )
        )
        self._embed_fn = embed_fn
        self.max_candidates = max_candidates
        self._ollama_failed_reason: str | None = None
        self._active_backend: str = (
            CUSTOM_BACKEND
            if embed_fn is not None
            else (LEXICAL_BACKEND if normalized_backend == LEXICAL_BACKEND else OLLAMA_BACKEND)
        )
        self._active_model: str = (
            self.embed_model
            if embed_fn is not None or normalized_backend != LEXICAL_BACKEND
            else LEXICAL_MODEL_NAME
        )

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    question TEXT NOT NULL,
                    question_norm TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    tools_used TEXT NOT NULL DEFAULT '[]',
                    trace_path TEXT,
                    created_at TEXT NOT NULL,
                    embed_backend TEXT NOT NULL,
                    embed_model TEXT NOT NULL,
                    dims INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    UNIQUE(question_norm, embed_backend, embed_model)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_space
                ON memories(embed_backend, embed_model, dims, created_at DESC)
                """
            )

    @property
    def last_warning(self) -> str | None:
        """Return fallback reason if ``auto`` switched away from Ollama embeddings."""
        return self._ollama_failed_reason

    @property
    def active_backend(self) -> str:
        """Return the effective embedding backend currently in use."""
        return self._active_backend

    @property
    def active_embed_model(self) -> str:
        """Return the effective embedding model identifier currently in use."""
        return self._active_model

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> VectorMemoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _embed(self, texts: Sequence[str]) -> tuple[list[list[float]], str, str]:
        text_list = [str(item) for item in texts]
        if not text_list:
            return [], self._active_backend, self._active_model

        if self._embed_fn is not None:
            raw_vecs = self._embed_fn(text_list)
            if len(raw_vecs) != len(text_list):
                raise MemoryEmbeddingError(
                    f"Custom embed_fn returned {len(raw_vecs)} vectors for {len(text_list)} inputs."
                )
            normalized = [_l2_normalize(v) for v in raw_vecs]
            self._active_backend = CUSTOM_BACKEND
            self._active_model = self.embed_model or CUSTOM_BACKEND
            return normalized, self._active_backend, self._active_model

        if self.embed_backend == LEXICAL_BACKEND or self._ollama_failed_reason is not None:
            self._active_backend = LEXICAL_BACKEND
            self._active_model = LEXICAL_MODEL_NAME
            return lexical_embed(text_list), LEXICAL_BACKEND, LEXICAL_MODEL_NAME

        try:
            vectors = ollama_embed(text_list, model=self.embed_model)
        except MemoryEmbeddingError as exc:
            if self.embed_backend == OLLAMA_BACKEND:
                raise
            self._ollama_failed_reason = (
                f"{exc}; falling back to zero-dependency '{LEXICAL_BACKEND}' embeddings."
            )
            logger.warning("%s", self._ollama_failed_reason)
            self._active_backend = LEXICAL_BACKEND
            self._active_model = LEXICAL_MODEL_NAME
            return lexical_embed(text_list), LEXICAL_BACKEND, LEXICAL_MODEL_NAME

        self._active_backend = OLLAMA_BACKEND
        self._active_model = self.embed_model
        return vectors, OLLAMA_BACKEND, self.embed_model

    def _existing_timestamps(self, embed_backend: str, embed_model: str) -> dict[str, str]:
        rows = self._conn.execute(
            """
            SELECT question_norm, created_at
            FROM memories
            WHERE embed_backend = ? AND embed_model = ?
            """,
            (embed_backend, embed_model),
        ).fetchall()
        return {str(row["question_norm"]): str(row["created_at"]) for row in rows}

    def add(
        self,
        question: str,
        answer: str,
        *,
        model: str = "",
        tools_used: Sequence[str] = (),
        trace_path: str | Path | None = None,
        run_id: str | None = None,
        created_at: str | None = None,
    ) -> MemoryEntry | None:
        """Embed and upsert a single ``(question, answer)`` entry."""
        added = self.add_many(
            [
                {
                    "question": question,
                    "answer": answer,
                    "model": model,
                    "tools_used": list(tools_used),
                    "trace_path": str(trace_path) if trace_path is not None else None,
                    "run_id": run_id,
                    "created_at": created_at or _utc_now_iso(),
                }
            ]
        )
        return added[0] if added else None

    def add_many(
        self,
        records: Sequence[dict[str, Any]],
        *,
        precomputed_vectors: Sequence[Sequence[float]] | None = None,
        vector_backend: str | None = None,
        vector_model: str | None = None,
    ) -> list[MemoryEntry]:
        """Batch-embed and upsert query-answer records into SQLite."""
        deduped: dict[str, dict[str, Any]] = {}
        for rec in records:
            question = str(rec.get("question") or "").strip()
            answer = str(rec.get("answer") or "").strip()
            if not question or not answer:
                continue
            q_norm = _normalize_question(question)
            created = str(rec.get("created_at") or _utc_now_iso())
            prev = deduped.get(q_norm)
            if prev is None or created >= str(prev["created_at"]):
                tools = tuple(
                    str(t).strip()
                    for t in (rec.get("tools_used") or ())
                    if str(t).strip()
                )
                deduped[q_norm] = {
                    "question": question,
                    "question_norm": q_norm,
                    "answer": answer,
                    "model": str(rec.get("model") or ""),
                    "tools_used": tools,
                    "trace_path": str(rec["trace_path"]) if rec.get("trace_path") else None,
                    "run_id": str(rec["run_id"]) if rec.get("run_id") else None,
                    "created_at": created,
                }

        if not deduped:
            return []

        ordered = list(deduped.values())
        if precomputed_vectors is not None:
            if len(precomputed_vectors) != len(ordered):
                raise ValueError(
                    "precomputed_vectors length must match deduplicated valid records."
                )
            vectors = [_l2_normalize(v) for v in precomputed_vectors]
            backend = vector_backend or self._active_backend
            embed_model = vector_model or self._active_model
        else:
            vectors, backend, embed_model = self._embed(
                [item["question"] for item in ordered]
            )

        entries: list[MemoryEntry] = []
        with self._conn:
            for item, vec in zip(ordered, vectors):
                dims = len(vec)
                blob = _pack_vector(vec)
                tools_json = json.dumps(list(item["tools_used"]), ensure_ascii=False)
                self._conn.execute(
                    """
                    INSERT INTO memories (
                        run_id, question, question_norm, answer, model,
                        tools_used, trace_path, created_at,
                        embed_backend, embed_model, dims, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(question_norm, embed_backend, embed_model) DO UPDATE SET
                        run_id = excluded.run_id,
                        question = excluded.question,
                        answer = excluded.answer,
                        model = excluded.model,
                        tools_used = excluded.tools_used,
                        trace_path = excluded.trace_path,
                        created_at = excluded.created_at,
                        dims = excluded.dims,
                        embedding = excluded.embedding
                    WHERE excluded.created_at >= memories.created_at
                    """,
                    (
                        item["run_id"],
                        item["question"],
                        item["question_norm"],
                        item["answer"],
                        item["model"],
                        tools_json,
                        item["trace_path"],
                        item["created_at"],
                        backend,
                        embed_model,
                        dims,
                        sqlite3.Binary(blob),
                    ),
                )
                row = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE question_norm = ? AND embed_backend = ? AND embed_model = ?
                    """,
                    (item["question_norm"], backend, embed_model),
                ).fetchone()
                if row is not None:
                    entries.append(self._row_to_entry(row, score=1.0))

        return entries

    def remember(self, result: Any) -> MemoryEntry | None:
        """Persist a successful ``AgentResult`` (or compatible object) into memory."""
        if getattr(result, "status", None) != "success":
            return None
        question = str(getattr(result, "question", "") or "").strip()
        answer = str(getattr(result, "answer", "") or "").strip()
        if not question or not answer:
            return None

        trace = getattr(result, "trace", None)
        trace_dict = trace if isinstance(trace, dict) else {}
        tools_used = _extract_tools_used(trace_dict.get("steps"))
        trace_path = getattr(result, "trace_path", None)
        return self.add(
            question=question,
            answer=answer,
            model=str(trace_dict.get("model") or ""),
            tools_used=tools_used,
            trace_path=trace_path,
            run_id=trace_dict.get("run_id"),
            created_at=trace_dict.get("finished_at") or trace_dict.get("started_at"),
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = config.MEMORY_TOP_K,
        min_score: float | None = None,
        exclude_exact: bool = False,
    ) -> list[MemoryEntry]:
        """Return up to ``top_k`` past queries ordered by cosine similarity."""
        if not isinstance(query, str) or not query.strip():
            return []
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

        clean_query = query.strip()
        query_norm = _normalize_question(clean_query)
        vectors, backend, embed_model = self._embed([clean_query])
        q_vec = vectors[0]
        q_arr = array("f", q_vec)
        dims = len(q_arr)

        effective_min = (
            min_score
            if min_score is not None
            else (
                config.MEMORY_LEXICAL_MIN_SCORE
                if backend == LEXICAL_BACKEND
                else config.MEMORY_MIN_SCORE
            )
        )

        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE embed_backend = ? AND embed_model = ? AND dims = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (backend, embed_model, dims, self.max_candidates),
        ).fetchall()

        scored: list[tuple[float, str, sqlite3.Row]] = []
        for row in rows:
            if exclude_exact and row["question_norm"] == query_norm:
                continue
            row_arr = _unpack_vector(row["embedding"])
            if len(row_arr) != dims:
                continue
            score = _cosine_similarity(q_arr, row_arr)
            if score >= effective_min:
                scored.append((score, str(row["created_at"]), row))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [
            self._row_to_entry(row, score=round(score, 6))
            for score, _, row in scored[:top_k]
        ]

    def count(self, *, embed_backend: str | None = None) -> int:
        """Return the number of stored memories (optionally filtered by backend)."""
        if embed_backend is None:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM memories").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM memories WHERE embed_backend = ?",
                (embed_backend,),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def clear(self) -> int:
        """Delete all stored memories and return the number of removed rows."""
        with self._conn:
            cur = self._conn.execute("DELETE FROM memories")
            return int(cur.rowcount)

    @staticmethod
    def _row_to_entry(row: sqlite3.Row, *, score: float) -> MemoryEntry:
        try:
            raw_tools = json.loads(row["tools_used"] or "[]")
            tools = tuple(str(t) for t in raw_tools if isinstance(t, str) and t.strip())
        except (TypeError, ValueError):
            tools = ()
        return MemoryEntry(
            id=int(row["id"]),
            question=str(row["question"]),
            answer=str(row["answer"]),
            model=str(row["model"]),
            tools_used=tools,
            trace_path=str(row["trace_path"]) if row["trace_path"] else None,
            run_id=str(row["run_id"]) if row["run_id"] else None,
            created_at=str(row["created_at"]),
            embed_backend=str(row["embed_backend"]),
            embed_model=str(row["embed_model"]),
            score=score,
        )


def _extract_tools_used(steps: Any) -> tuple[str, ...]:
    if not isinstance(steps, list):
        return ()
    ordered: list[str] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        action = step.get("action")
        if not isinstance(action, str):
            continue
        clean = action.strip()
        if not clean or clean.lower() == "finish":
            continue
        if clean not in ordered:
            ordered.append(clean)
    return tuple(ordered)


def _dedupe_candidate_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_norm: dict[str, dict[str, Any]] = {}
    for rec in records:
        q_norm = _normalize_question(str(rec["question"]))
        prev = by_norm.get(q_norm)
        if prev is None or str(rec["created_at"]) >= str(prev["created_at"]):
            by_norm[q_norm] = rec
    ordered = list(by_norm.values())
    ordered.sort(key=lambda item: str(item["created_at"]))
    return ordered


def index_traces(
    trace_dir: str | Path = config.AGENT_TRACE_DIR,
    *,
    store: VectorMemoryStore | None = None,
    db_path: str | Path = config.MEMORY_DB_PATH,
    embed_model: str | None = None,
    embed_backend: str = "auto",
    recursive: bool = True,
    statuses: Sequence[str] = ("success",),
    batch_size: int = 32,
    reindex: bool = False,
) -> IndexStats:
    """Index saved trace JSON files from ``trace_dir`` into SQLite vector memory."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")

    root = Path(trace_dir)
    if not root.exists():
        resolved_backend = (
            store.active_backend
            if store is not None
            else (LEXICAL_BACKEND if embed_backend == LEXICAL_BACKEND else OLLAMA_BACKEND)
        )
        resolved_model = (
            store.active_embed_model
            if store is not None
            else (embed_model or resolve_embed_model())
        )
        return IndexStats(
            scanned=0,
            indexed=0,
            skipped_status=0,
            skipped_invalid=0,
            skipped_existing=0,
            errors=0,
            embed_backend=resolved_backend,
            embed_model=resolved_model,
        )

    files = sorted(root.rglob("trace_*.json") if recursive else root.glob("trace_*.json"))
    allowed_statuses = {s.strip().lower() for s in statuses if isinstance(s, str) and s.strip()}

    scanned = len(files)
    skipped_status = 0
    skipped_invalid = 0
    errors = 0
    raw_records: list[dict[str, Any]] = []

    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping unreadable trace %s: %s", path, exc)
            errors += 1
            continue

        if not isinstance(payload, dict):
            skipped_invalid += 1
            continue

        status = str(payload.get("status") or "").strip().lower()
        if status not in allowed_statuses:
            skipped_status += 1
            continue

        question = str(payload.get("question") or "").strip()
        answer = str(payload.get("final_answer") or "").strip()
        if not question or not answer or answer == "Max steps reached.":
            skipped_invalid += 1
            continue

        created_at = str(
            payload.get("finished_at")
            or payload.get("started_at")
            or datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        )
        raw_records.append(
            {
                "question": question,
                "answer": answer,
                "model": str(payload.get("model") or ""),
                "tools_used": _extract_tools_used(payload.get("steps")),
                "trace_path": str(path),
                "run_id": payload.get("run_id"),
                "created_at": created_at,
            }
        )

    candidates = _dedupe_candidate_records(raw_records)
    deduped_away = len(raw_records) - len(candidates)

    owns_store = store is None
    active_store = store or VectorMemoryStore(
        db_path=db_path,
        embed_model=embed_model,
        embed_backend=embed_backend,
    )

    try:
        if not candidates:
            return IndexStats(
                scanned=scanned,
                indexed=0,
                skipped_status=skipped_status,
                skipped_invalid=skipped_invalid,
                skipped_existing=deduped_away,
                errors=errors,
                embed_backend=active_store.active_backend,
                embed_model=active_store.active_embed_model,
            )

        prefetched: dict[str, tuple[list[float], str, str]] = {}
        target_backend, target_model = _resolve_index_space(
            active_store=active_store,
            candidates=candidates,
            reindex=reindex,
            prefetched=prefetched,
        )

        existing_map = (
            {}
            if reindex
            else active_store._existing_timestamps(target_backend, target_model)
        )

        to_index: list[dict[str, Any]] = []
        skipped_existing = deduped_away
        for rec in candidates:
            q_norm = _normalize_question(rec["question"])
            prev_ts = existing_map.get(q_norm)
            if prev_ts is not None and str(rec["created_at"]) <= prev_ts:
                skipped_existing += 1
                continue
            to_index.append(rec)

        indexed = 0
        for start in range(0, len(to_index), batch_size):
            batch = to_index[start : start + batch_size]
            if prefetched:
                uncached_qs = [
                    item["question"]
                    for item in batch
                    if _normalize_question(item["question"]) not in prefetched
                ]
                if uncached_qs:
                    new_vecs, vec_backend, vec_model = active_store._embed(uncached_qs)
                    for q_text, vec in zip(uncached_qs, new_vecs):
                        prefetched[_normalize_question(q_text)] = (vec, vec_backend, vec_model)
                first_backend, first_model = prefetched[_normalize_question(batch[0]["question"])][1:]
                if all(
                    prefetched[_normalize_question(item["question"])][1:]
                    == (first_backend, first_model)
                    for item in batch
                ):
                    batch_vecs = [
                        prefetched[_normalize_question(item["question"])][0]
                        for item in batch
                    ]
                    added = active_store.add_many(
                        batch,
                        precomputed_vectors=batch_vecs,
                        vector_backend=first_backend,
                        vector_model=first_model,
                    )
                    indexed += len(added)
                    continue
            added = active_store.add_many(batch)
            indexed += len(added)

        return IndexStats(
            scanned=scanned,
            indexed=indexed,
            skipped_status=skipped_status,
            skipped_invalid=skipped_invalid,
            skipped_existing=skipped_existing,
            errors=errors,
            embed_backend=active_store.active_backend,
            embed_model=active_store.active_embed_model,
        )
    finally:
        if owns_store:
            active_store.close()


def _resolve_index_space(
    *,
    active_store: VectorMemoryStore,
    candidates: Sequence[dict[str, Any]],
    reindex: bool,
    prefetched: dict[str, tuple[list[float], str, str]],
) -> tuple[str, str]:
    if active_store._embed_fn is not None:
        return CUSTOM_BACKEND, active_store.embed_model or CUSTOM_BACKEND
    if active_store.embed_backend == LEXICAL_BACKEND or active_store._ollama_failed_reason is not None:
        return LEXICAL_BACKEND, LEXICAL_MODEL_NAME
    if active_store.embed_backend == OLLAMA_BACKEND:
        return OLLAMA_BACKEND, active_store.embed_model

    # embed_backend == "auto": skip probe if all candidates already exist under ollama.
    existing_ollama = (
        {}
        if reindex
        else active_store._existing_timestamps(OLLAMA_BACKEND, active_store.embed_model)
    )
    pending_ollama = [
        rec
        for rec in candidates
        if existing_ollama.get(_normalize_question(rec["question"])) is None
        or str(rec["created_at"]) > existing_ollama[_normalize_question(rec["question"])]
    ]
    if not pending_ollama:
        return OLLAMA_BACKEND, active_store.embed_model

    first = pending_ollama[0]
    vecs, backend, model = active_store._embed([first["question"]])
    prefetched[_normalize_question(first["question"])] = (vecs[0], backend, model)
    return backend, model


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.memory",
        description="Index ReAct traces and query SQLite vector memory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    index_cmd = sub.add_parser("index", help="Index JSON traces into SQLite memory.")
    index_cmd.add_argument("--trace-dir", default=config.AGENT_TRACE_DIR)
    index_cmd.add_argument("--db", default=config.MEMORY_DB_PATH)
    index_cmd.add_argument("--backend", choices=_SUPPORTED_BACKENDS, default="auto")
    index_cmd.add_argument("--embed-model", default=None)
    index_cmd.add_argument("--reindex", action="store_true")

    search_cmd = sub.add_parser("search", help="Search similar past queries.")
    search_cmd.add_argument("query", help="Query string to search for.")
    search_cmd.add_argument("--db", default=config.MEMORY_DB_PATH)
    search_cmd.add_argument("--backend", choices=_SUPPORTED_BACKENDS, default="auto")
    search_cmd.add_argument("--embed-model", default=None)
    search_cmd.add_argument("--top-k", type=int, default=config.MEMORY_TOP_K)
    search_cmd.add_argument("--min-score", type=float, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI utility for indexing traces and inspecting vector memory."""
    args = _build_cli_parser().parse_args(list(argv) if argv is not None else None)
    if args.command == "index":
        with VectorMemoryStore(
            db_path=args.db,
            embed_model=args.embed_model,
            embed_backend=args.backend,
        ) as store:
            stats = index_traces(
                trace_dir=args.trace_dir,
                store=store,
                reindex=args.reindex,
            )
            if store.last_warning:
                print(f"Warning: {store.last_warning}", file=sys.stderr)
        print(
            f"Indexed {stats.indexed} trace(s) from {args.trace_dir} "
            f"(scanned={stats.scanned}, skipped_existing={stats.skipped_existing}, "
            f"skipped_status={stats.skipped_status}, errors={stats.errors}, "
            f"backend={stats.embed_backend}, model={stats.embed_model})."
        )
        return 0

    with VectorMemoryStore(
        db_path=args.db,
        embed_model=args.embed_model,
        embed_backend=args.backend,
    ) as store:
        matches = store.search(
            args.query,
            top_k=args.top_k,
            min_score=args.min_score,
        )
        if store.last_warning:
            print(f"Warning: {store.last_warning}", file=sys.stderr)
    if not matches:
        print("No matching past queries found.")
        return 0
    for idx, entry in enumerate(matches, start=1):
        print(f"[{idx}] score={entry.score:.4f} ({entry.created_at[:10]}) Q: {entry.question}")
        print(f"    A: {entry.answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
