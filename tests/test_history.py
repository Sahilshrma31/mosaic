"""Tests for schema migrations and reopening chats (GET /conversations). No Gemini calls."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

import agent
import main
import memory

client = TestClient(main.app)

SOURCE = {"n": 1, "id": "msg_005", "source": "gmail", "title": "Swiggy update", "url": "https://mail/5",
          "date": "2026-10-20"}


# ---- migrations ----

def test_a_new_database_is_at_the_latest_version(temp_memory):
    assert temp_memory.schema_version() == len(temp_memory.MIGRATIONS)


def test_a_database_from_before_migrations_is_upgraded_without_losing_data(tmp_path, monkeypatch):
    """A version-0 file, as every install had before migrations existed."""
    old = tmp_path / "old.db"
    db = sqlite3.connect(old)
    db.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,"
               " content TEXT NOT NULL, created_at TEXT NOT NULL)")
    db.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, fact TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL)")
    db.execute("INSERT INTO messages (conversation_id, role, content, created_at) VALUES ('c1', 'user', 'Hi', 'x')")
    db.execute("INSERT INTO memories (fact, created_at) VALUES ('Prefers backend roles', 'x')")
    db.commit()
    db.close()

    monkeypatch.setattr(memory, "DB_FILE", old)
    memory.init()
    memory.init()  # a second startup changes nothing

    assert memory.schema_version() == len(memory.MIGRATIONS)
    assert memory.recent_history("c1") == [("user", "Hi")]
    assert memory.all_facts() == ["Prefers backend roles"]
    assert memory.conversation("c1") == [{"role": "user", "content": "Hi", "sources": []}]


def test_a_failed_migration_leaves_the_last_good_version(tmp_path, monkeypatch):
    def broken(db):
        db.execute("CREATE TABLE half_done (x INTEGER)")
        raise RuntimeError("migration bug")

    monkeypatch.setattr(memory, "DB_FILE", tmp_path / "fresh.db")
    monkeypatch.setattr(memory, "MIGRATIONS", [*memory.MIGRATIONS, broken])
    with pytest.raises(RuntimeError):
        memory.init()
    assert memory.schema_version() == len(memory.MIGRATIONS) - 1  # the broken one rolled back
    with memory._connect() as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name = 'half_done'").fetchone() is None


# ---- storing and reopening chats ----

def test_an_answer_is_stored_with_its_sources(temp_memory):
    temp_memory.add_turn("chat-1", "Swiggy status?", "Rejected [1].", [SOURCE])
    assert temp_memory.conversation("chat-1") == [
        {"role": "user", "content": "Swiggy status?", "sources": []},
        {"role": "assistant", "content": "Rejected [1].", "sources": [SOURCE]},
    ]


def test_the_agent_saves_the_sources_it_cited(monkeypatch):
    async def fake_loop(question, model, hub, history, today=None, on_event=None, conversation_id=None):
        return agent.AgentReply(answer="Rejected [1].", sources=[SOURCE], model=model)

    monkeypatch.setattr(agent, "_run_loop", fake_loop)
    import asyncio

    asyncio.run(agent.run_agent("Swiggy status?", hub=None, conversation_id="chat-9"))
    assert memory.conversation("chat-9")[1]["sources"] == [SOURCE]


def test_a_chat_can_be_reopened_by_its_id(temp_memory):
    temp_memory.add_turn("chat-1", "Swiggy status?", "Rejected [1].", [SOURCE])
    response = client.get("/conversations/chat-1")
    assert response.status_code == 200
    assert response.json()[1]["sources"][0]["title"] == "Swiggy update"


def test_an_unknown_or_malformed_chat_id_is_refused():
    assert client.get("/conversations/no-such-chat").status_code == 404
    assert client.get("/conversations/bad%20id").status_code == 422


def test_recent_chats_are_listed_newest_first(temp_memory):
    temp_memory.add_turn("chat-a", "When is my Razorpay interview?", "28 Oct.")
    temp_memory.add_turn("chat-b", "Swiggy status?", "Rejected.")
    temp_memory.add_turn("chat-a", "What about Round 2?", "LLD.")
    chats = client.get("/conversations").json()
    assert [(c["id"], c["title"], c["turns"]) for c in chats] == [
        ("chat-a", "When is my Razorpay interview?", 2),
        ("chat-b", "Swiggy status?", 1),
    ]


def test_the_demo_never_lists_other_visitors_chats(monkeypatch, temp_memory):
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    temp_memory.add_turn("chat-a", "A private question", "An answer.")
    assert client.get("/conversations").status_code == 404
    assert client.get("/conversations/chat-a").status_code == 200  # only its own id opens a chat
