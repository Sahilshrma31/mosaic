"""Mosaic's memory, stored in a local SQLite file (mosaic.db).

Two kinds:
- Short-term: the messages of one conversation (table `messages`, keyed by conversation_id),
  so a follow-up like "What about Round 2?" knows what was asked before.
- Long-term: lasting facts about the student, e.g. "Google is the student's dream company"
  (table `memories`), shared by every conversation and added to the system prompt.

Also holds proposed Notion updates waiting for the student's approval (table `pending_actions`),
and one row of metrics per answered question (table `runs`), which /stats summarises.

Each function opens its own short connection: SQLite is a single local file, connecting is
cheap, and it keeps the functions safe to call from any request.
"""

import asyncio
import functools
import json
import math
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

DB_FILE = Path(__file__).parent / "mosaic.db"

# How many past question/answer pairs a new question sees. Older turns are left out to keep
# the prompt small: every extra token is resent on every round of the agent loop.
HISTORY_TURNS = 6

# How long a proposed Notion update can still be approved.
ACTION_TTL = timedelta(hours=1)

# Metrics older than this are deleted at startup, so the table can't grow forever.
RUNS_RETENTION = timedelta(days=30)


# The writer thread (see write()) keeps one connection open for the life of the process. In WAL
# mode, closing the *last* connection to a database checkpoints the log into the main file and
# fsyncs it: when every write opened and closed its own connection, each write paid for a
# checkpoint (1.5 ms instead of 0.13 ms). With this one always open, no other close is the last.
_writer_state = threading.local()


def _writer_connection() -> sqlite3.Connection:
    """The writer thread's long-lived connection, reopened if DB_FILE changed (as tests do)."""
    if getattr(_writer_state, "path", None) != DB_FILE:
        if getattr(_writer_state, "db", None) is not None:
            _writer_state.db.close()
        _writer_state.db = sqlite3.connect(DB_FILE, timeout=5)
        _writer_state.db.execute("PRAGMA synchronous=NORMAL")
        _writer_state.path = DB_FILE
    return _writer_state.db


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """A connection for one unit of work: committed on success, rolled back on error.

    On the writer thread this is its long-lived connection; everywhere else a fresh one that
    is always closed afterwards.

    `with sqlite3.connect(...) as db:` only commits or rolls back: it never closes the
    connection, so each call would leave an open file handle behind until garbage collection.
    The timeout makes a writer wait up to 5s for another writer's lock instead of failing at once.

    synchronous=NORMAL: in WAL mode (set in init) a commit no longer waits for an fsync to
    disk; the WAL is synced at checkpoints instead. A crash can lose the last few commits but
    never corrupts the file, a fair trade for chat history and metrics.
    """
    if getattr(_writer_state, "is_writer", False):
        db = _writer_connection()
        with db:  # commit on success, rollback on exception
            yield db
        return
    db = sqlite3.connect(DB_FILE, timeout=5)
    db.execute("PRAGMA synchronous=NORMAL")
    try:
        with db:
            yield db
    finally:
        db.close()


def _now() -> str:
    return datetime.now(UTC).isoformat()


# Every write from the async code goes through this one thread. SQLite allows one writer at a
# time; with many threads writing at once, the losers sleep in SQLite's busy handler (1, 2, 5,
# 10 ms...), which showed up as tail latency in the load test. One writer thread turns that
# contention into a short queue, and keeps the writes off the event loop.
def _mark_writer() -> None:
    _writer_state.is_writer = True


_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sqlite-writer", initializer=_mark_writer)


async def write(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run one of this module's write functions on the writer thread and wait for it."""
    return await asyncio.get_running_loop().run_in_executor(_writer, functools.partial(fn, *args, **kwargs))


def ping() -> None:
    """Raise if the database can't be read (used by the /readyz check)."""
    with _connect() as db:
        db.execute("SELECT 1 FROM messages LIMIT 1").fetchall()


def _baseline(db: sqlite3.Connection) -> None:
    """Migration 1: the schema as it was before versioning. Every statement is IF NOT EXISTS, so
    it also runs cleanly on a database created before migrations existed (user_version 0)."""
    db.execute(
        """CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    db.execute("CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages (conversation_id, id)")
    db.execute(
        """CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY,
            fact TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        )"""
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS pending_actions (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            row_id TEXT NOT NULL,
            title TEXT NOT NULL,
            from_status TEXT NOT NULL,
            to_status TEXT NOT NULL,
            state TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    # No question text and no conversation id: the metrics say how the system behaves,
    # not what anyone asked, so /stats can be shown without exposing anybody's data.
    db.execute(
        """CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            model TEXT NOT NULL,
            latency_ms INTEGER NOT NULL,
            rounds INTEGER NOT NULL,
            tool_calls INTEGER NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            cached INTEGER NOT NULL
        )"""
    )
    db.execute("CREATE INDEX IF NOT EXISTS runs_by_time ON runs (created_at)")


def _message_sources(db: sqlite3.Connection) -> None:
    """Migration 2: store an answer's sources with it, so a reopened chat shows its citations.
    NULL for messages saved before, which then show as plain text."""
    db.execute("ALTER TABLE messages ADD COLUMN sources TEXT")


# Schema changes, in order. A database records how many it has applied in `PRAGMA user_version`,
# so each runs exactly once, on old databases and new ones alike. A change to the schema is a
# new function added at the end of this list, never an edit to one that has already shipped.
MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [_baseline, _message_sources]


def schema_version() -> int:
    with _connect() as db:
        return int(db.execute("PRAGMA user_version").fetchone()[0])


def init() -> None:
    """Bring the database up to the latest schema. Safe to call on every startup.

    Each pending migration runs in its own transaction together with the version bump, so a
    failure leaves the database at the last fully applied version, never half-migrated.

    Also switches the file to write-ahead logging (WAL), which is stored in the file itself:
    readers no longer block the writer or each other, and commits are much cheaper. Under a
    load test of 200 concurrent questions, the default journal's per-commit fsyncs were most of
    the server's overhead.
    """
    with _connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
    for version, migrate in enumerate(MIGRATIONS, start=1):
        with _connect() as db:
            if db.execute("PRAGMA user_version").fetchone()[0] >= version:
                continue
            # An explicit BEGIN: Python's sqlite3 only opens a transaction by itself before
            # INSERT/UPDATE/DELETE, so DDL like CREATE or ALTER TABLE would commit on the spot
            # and a failed migration would leave half its changes behind.
            db.execute("BEGIN")
            migrate(db)
            db.execute(f"PRAGMA user_version = {version}")  # PRAGMA takes no ? parameters
    with _connect() as db:
        cutoff = (datetime.now(UTC) - RUNS_RETENTION).isoformat()
        db.execute("DELETE FROM runs WHERE created_at < ?", (cutoff,))


def add_turn(conversation_id: str, question: str, answer: str, sources: list[dict] | None = None) -> None:
    """Save a question and its answer together, in one transaction (one commit instead of two).

    The answer's sources are stored with it as JSON, so a reopened chat can show its citations.
    """
    now = _now()
    with _connect() as db:
        db.executemany(
            "INSERT INTO messages (conversation_id, role, content, created_at, sources) VALUES (?, ?, ?, ?, ?)",
            [(conversation_id, "user", question, now, None),
             (conversation_id, "assistant", answer, now, json.dumps(sources) if sources else None)],
        )


def conversation(conversation_id: str, limit: int = 200) -> list[dict]:
    """The messages of one chat, oldest first, for showing it again: [{role, content, sources}]."""
    with _connect() as db:
        rows = db.execute(
            "SELECT role, content, sources FROM messages WHERE conversation_id = ? ORDER BY id LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
    return [{"role": role, "content": content, "sources": json.loads(sources) if sources else []}
            for role, content, sources in rows]


def recent_conversations(limit: int = 20) -> list[dict]:
    """The latest chats, newest first, each titled by its first question: [{id, title, updated_at, turns}]."""
    with _connect() as db:
        rows = db.execute(
            """SELECT conversation_id,
                      (SELECT content FROM messages first WHERE first.conversation_id = m.conversation_id
                       AND first.role = 'user' ORDER BY first.id LIMIT 1),
                      MAX(created_at), SUM(role = 'user')
               FROM messages m GROUP BY conversation_id ORDER BY MAX(id) DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [{"id": cid, "title": (title or "")[:80], "updated_at": updated, "turns": turns}
            for cid, title, updated, turns in rows]


def add_message(conversation_id: str, role: str, content: str) -> None:
    """Save one turn of a conversation ("user" question or "assistant" answer)."""
    with _connect() as db:
        db.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, _now()),
        )


def recent_history(conversation_id: str) -> list[tuple[str, str]]:
    """The last HISTORY_TURNS question/answer pairs of a conversation, oldest first.

    Fetched newest-first with a LIMIT (so only the tail is read), then reversed into
    reading order for the prompt.
    """
    with _connect() as db:
        rows = db.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, HISTORY_TURNS * 2),
        ).fetchall()
    return list(reversed(rows))


def remember(fact: str) -> bool:
    """Save a long-term fact. Returns False if the exact fact was already saved (UNIQUE column)."""
    with _connect() as db:
        cursor = db.execute("INSERT OR IGNORE INTO memories (fact, created_at) VALUES (?, ?)", (fact.strip(), _now()))
        return cursor.rowcount == 1


def all_facts() -> list[str]:
    """Every long-term fact, oldest first."""
    with _connect() as db:
        return [row[0] for row in db.execute("SELECT fact FROM memories ORDER BY id")]


def fact_items() -> list[dict]:
    """Every long-term fact with its id, oldest first, so a single one can be forgotten."""
    with _connect() as db:
        return [{"id": row[0], "fact": row[1]} for row in db.execute("SELECT id, fact FROM memories ORDER BY id")]


def forget(fact_id: int) -> bool:
    """Delete one long-term fact. Returns False if there was no fact with that id."""
    with _connect() as db:
        return db.execute("DELETE FROM memories WHERE id = ?", (fact_id,)).rowcount == 1


def create_action(conversation_id: str, row_id: str, title: str, from_status: str, to_status: str) -> str:
    """Store an update the agent proposed, waiting for the student's decision. Returns its id.

    The server keeps what will change, so an approval click can only confirm this exact
    update: the browser sends just the id, never a row or a status of its own.
    """
    action_id = uuid.uuid4().hex
    with _connect() as db:
        db.execute(
            "INSERT INTO pending_actions"
            " (id, conversation_id, row_id, title, from_status, to_status, state, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)",
            (action_id, conversation_id, row_id, title, from_status, to_status, _now()),
        )
    return action_id


def claim_action(action_id: str, conversation_id: str) -> dict | None:
    """Take a pending action for processing, or return None if it can't be decided any more.

    One UPDATE both checks and changes the state, so a double click can't run an update twice.
    It must belong to the same conversation and be under ACTION_TTL old: an old card shouldn't
    apply a change based on data that may no longer be true.
    """
    cutoff = (datetime.now(UTC) - ACTION_TTL).isoformat()
    with _connect() as db:
        claimed = db.execute(
            "UPDATE pending_actions SET state = 'processing'"
            " WHERE id = ? AND conversation_id = ? AND state = 'pending' AND created_at >= ?",
            (action_id, conversation_id, cutoff),
        ).rowcount
        if not claimed:
            return None
        row = db.execute(
            "SELECT id, row_id, title, from_status, to_status FROM pending_actions WHERE id = ?", (action_id,)
        ).fetchone()
    return dict(zip(("id", "row_id", "title", "from_status", "to_status"), row, strict=True))


def finish_action(action_id: str, state: str) -> None:
    """Record how a claimed action ended: applied, rejected, stale or failed."""
    with _connect() as db:
        db.execute("UPDATE pending_actions SET state = ? WHERE id = ?", (state, action_id))


def record_run(status: str, model: str, latency_ms: int, rounds: int = 0, tool_calls: int = 0,
               input_tokens: int = 0, output_tokens: int = 0, cached: bool = False) -> None:
    """Store the metrics of one answered question (see agent.run_agent and the answer cache)."""
    with _connect() as db:
        db.execute(
            "INSERT INTO runs (created_at, status, model, latency_ms, rounds, tool_calls, input_tokens,"
            " output_tokens, cached) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), status, model, latency_ms, rounds, tool_calls, input_tokens, output_tokens, int(cached)),
        )


def _percentile(sorted_values: list[int], fraction: float) -> int | None:
    """Nearest-rank percentile of an already sorted list: p95 is the value 95% of runs stay under."""
    if not sorted_values:
        return None
    rank = max(1, math.ceil(len(sorted_values) * fraction))
    return sorted_values[rank - 1]


def run_stats(hours: int = 24) -> dict:
    """Summarise the runs of the last `hours`: volume, outcomes, latency percentiles and cost.

    Latency percentiles cover answered questions only (status ok or incomplete, not cached):
    errors and timeouts are counted in `by_status` instead, and a cache hit takes milliseconds,
    which would make the model's real latency look better than it is.
    """
    since = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
    with _connect() as db:
        rows = db.execute(
            "SELECT status, model, latency_ms, rounds, tool_calls, input_tokens, output_tokens, cached"
            " FROM runs WHERE created_at >= ?",
            (since,),
        ).fetchall()
    by_status: dict[str, int] = {}
    by_model: dict[str, int] = {}
    for status, model, *_ in rows:
        by_status[status] = by_status.get(status, 0) + 1
        if model:
            by_model[model] = by_model.get(model, 0) + 1
    answered = [row for row in rows if row[0] in ("ok", "incomplete") and not row[7]]
    latencies = sorted(row[2] for row in answered)
    total = len(rows)
    failed = sum(by_status.get(status, 0) for status in ("error", "timeout", "overloaded"))
    return {
        "window_hours": hours,
        "questions": total,
        "by_status": by_status,
        "by_model": by_model,
        "error_rate": round(failed / total, 3) if total else 0.0,
        "cache_hits": sum(1 for row in rows if row[7]),
        "latency_ms": {
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
            "max": latencies[-1] if latencies else None,
        },
        "avg_rounds": round(sum(row[3] for row in answered) / len(answered), 2) if answered else None,
        "avg_tool_calls": round(sum(row[4] for row in answered) / len(answered), 2) if answered else None,
        "tokens": {
            "input": sum(row[5] for row in rows),
            "output": sum(row[6] for row in rows),
            "avg_per_answer": round(sum(row[5] + row[6] for row in answered) / len(answered)) if answered else None,
        },
    }
