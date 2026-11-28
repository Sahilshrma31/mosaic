"""Tests for memory.py. Each test gets its own empty SQLite file (temp_memory fixture)."""


def test_history_round_trip(temp_memory):
    temp_memory.add_message("chat-1", "user", "When is my Razorpay interview?")
    temp_memory.add_message("chat-1", "assistant", "28 Oct, 3 PM.")
    assert temp_memory.recent_history("chat-1") == [
        ("user", "When is my Razorpay interview?"),
        ("assistant", "28 Oct, 3 PM."),
    ]


def test_conversations_are_kept_separate(temp_memory):
    temp_memory.add_message("chat-1", "user", "When is my Razorpay interview?")
    assert temp_memory.recent_history("chat-2") == []


def test_only_the_last_turns_are_replayed(temp_memory):
    turns = temp_memory.HISTORY_TURNS + 2
    for i in range(turns):
        temp_memory.add_message("chat-1", "user", f"q{i}")
        temp_memory.add_message("chat-1", "assistant", f"a{i}")

    history = temp_memory.recent_history("chat-1")
    assert len(history) == temp_memory.HISTORY_TURNS * 2
    assert history[0] == ("user", "q2")  # the two oldest turns were left out
    assert history[-1] == ("assistant", f"a{turns - 1}")


def test_duplicate_fact_is_saved_once(temp_memory):
    assert temp_memory.remember("Prefers backend roles") is True
    assert temp_memory.remember("Prefers backend roles") is False
    assert temp_memory.all_facts() == ["Prefers backend roles"]


def test_fact_whitespace_is_trimmed(temp_memory):
    temp_memory.remember("  Google is my dream company  ")
    assert temp_memory.all_facts() == ["Google is my dream company"]


def test_every_connection_is_closed(temp_memory, monkeypatch):
    """Regression: `with sqlite3.connect() as db` commits but never closes, which leaked one
    open file handle per call until garbage collection."""
    import sqlite3

    opened: list = []
    real_connect = sqlite3.connect

    class TrackedConnection(sqlite3.Connection):
        closed = False

        def close(self):
            self.closed = True
            super().close()

    def tracking_connect(*args, **kwargs):
        connection = real_connect(*args, factory=TrackedConnection, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(temp_memory.sqlite3, "connect", tracking_connect)
    temp_memory.add_message("chat-1", "user", "Hi")
    temp_memory.recent_history("chat-1")
    temp_memory.remember("Prefers backend roles")
    temp_memory.all_facts()
    temp_memory.run_stats()
    assert opened and all(connection.closed for connection in opened)


def test_a_failed_write_is_rolled_back(temp_memory):
    import pytest

    with pytest.raises(RuntimeError), temp_memory._connect() as db:
        db.execute("INSERT INTO memories (fact, created_at) VALUES ('half-done', 'now')")
        raise RuntimeError("crash in the middle of a unit of work")
    assert temp_memory.all_facts() == []


def test_writes_go_through_one_long_lived_writer_connection(temp_memory):
    """The writer thread reuses its connection: closing a WAL database's last connection
    checkpoints it, which made every write ten times slower when each one reconnected."""
    import asyncio

    async def scenario():
        first = await temp_memory.write(lambda: id(temp_memory._writer_connection()))
        await temp_memory.write(temp_memory.add_turn, "chat-1", "When is my Razorpay interview?", "28 Oct.")
        second = await temp_memory.write(lambda: id(temp_memory._writer_connection()))
        return first, second

    first, second = asyncio.run(scenario())
    assert first == second
    assert temp_memory.recent_history("chat-1") == [
        ("user", "When is my Razorpay interview?"), ("assistant", "28 Oct."),
    ]


def test_the_database_uses_write_ahead_logging(temp_memory):
    with temp_memory._connect() as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_long_earlier_answers_are_shortened_when_replayed(temp_memory):
    import agent

    temp_memory.add_turn("chat-1", "List everything", "x" * 5000 + " [3]")
    question, answer = agent._history_contents("chat-1")
    replayed = answer.parts[0].text
    assert len(replayed) <= agent.HISTORY_MESSAGE_CHARS + len(" [shortened]")
    assert replayed.endswith("[shortened]") and question.parts[0].text == "List everything"
