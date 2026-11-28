"""Tests for the answer cache and the per-client rate limiter, as units and through the API.

Both take an injectable clock, so expiry and refill are tested instantly without sleeping.
"""

import pytest
from fastapi.testclient import TestClient

import agent
import main
from agent import AgentReply
from answer_cache import AnswerCache, make_key, normalize
from ratelimit import TokenBucketLimiter

client = TestClient(main.app)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# ---- answer cache: units ----

def test_trivially_different_questions_share_a_key():
    assert normalize("  When is my Razorpay   interview? ") == normalize("when is my razorpay interview")
    assert make_key("When is my Razorpay interview?", None, []) == make_key("when is my razorpay interview", None, [])


def test_the_key_depends_on_date_and_facts():
    from datetime import date

    base = make_key("Which applications fit me?", date(2026, 10, 24), [])
    assert base != make_key("Which applications fit me?", date(2026, 10, 25), [])
    assert base != make_key("Which applications fit me?", date(2026, 10, 24), ["Prefers backend roles"])


def test_entries_expire_after_the_ttl():
    clock = FakeClock()
    cache = AnswerCache(ttl_s=60, clock=clock)
    cache.put("k", "answer")
    clock.now += 59
    assert cache.get("k") == "answer"
    clock.now += 2
    assert cache.get("k") is None
    assert len(cache) == 0


def test_least_recently_used_entry_is_evicted():
    cache = AnswerCache(max_entries=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")  # a is now more recent than b
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3


def test_stored_values_are_isolated_from_callers():
    cache = AnswerCache()
    value = {"sources": [1]}
    cache.put("k", value)
    value["sources"].append(2)  # changing the original after put...
    got = cache.get("k")
    got["sources"].append(3)  # ...or the copy after get...
    assert cache.get("k") == {"sources": [1]}  # ...never changes what's stored


# ---- answer cache: through the API ----

@pytest.fixture
def counting_agent(monkeypatch):
    """A fake agent that counts how often it's really asked."""
    calls: list[str] = []

    async def fake_run_agent(question, hub, conversation_id=None, today=None, on_event=None):
        calls.append(question)
        return AgentReply(answer=f"Answer {len(calls)}", model="fake-model")

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    monkeypatch.setattr(main, "DATA_MODE", "mock")
    return calls


def test_a_repeated_question_is_served_from_the_cache(counting_agent):
    first = client.post("/chat", json={"question": "When is my Razorpay interview?"}).json()
    second = client.post("/chat", json={"question": "when is my razorpay interview"}).json()
    assert counting_agent == ["When is my Razorpay interview?"]  # the model was asked once
    assert first["cached"] is False and second["cached"] is True
    assert second["answer"] == first["answer"]
    assert client.get("/stats").json()["cache_hits"] == 1


def test_a_cached_answer_still_becomes_chat_history(counting_agent, temp_memory):
    client.post("/chat", json={"question": "When is my Razorpay interview?"})
    client.post("/chat", json={"question": "When is my Razorpay interview?", "conversation_id": "chat-2"})
    assert temp_memory.recent_history("chat-2") == [
        ("user", "When is my Razorpay interview?"), ("assistant", "Answer 1"),
    ]


def test_follow_ups_are_never_cached(counting_agent, temp_memory):
    temp_memory.add_message("chat-1", "user", "When is my Razorpay interview?")
    temp_memory.add_message("chat-1", "assistant", "28 Oct.")
    for _ in range(2):
        client.post("/chat", json={"question": "What about Round 2?", "conversation_id": "chat-1"})
    assert len(counting_agent) == 2  # "Round 2" of which company depends on the chat


def test_live_data_is_never_cached(counting_agent, monkeypatch):
    monkeypatch.setattr(main, "DATA_MODE", "live")
    for _ in range(2):
        client.post("/chat", json={"question": "Any new mails?"})
    assert len(counting_agent) == 2


def test_answers_with_a_pending_update_are_not_cached(monkeypatch):
    calls = []

    async def fake_run_agent(question, hub, conversation_id=None, today=None, on_event=None):
        calls.append(question)
        return AgentReply(answer="Rejected.", actions=[{"id": "a1", "title": "Swiggy", "from_status": "Applied",
                                                         "to_status": "Rejected", "evidence": None}])

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    monkeypatch.setattr(main, "DATA_MODE", "mock")
    for _ in range(2):
        client.post("/chat", json={"question": "Swiggy status?"})
    assert len(calls) == 2  # the approval id belongs to one chat, so it must never be replayed


def test_failed_answers_are_not_cached(monkeypatch):
    calls = []

    async def fake_run_agent(question, hub, conversation_id=None, today=None, on_event=None):
        calls.append(question)
        return AgentReply(answer=agent.OVERLOADED_MESSAGE, status="overloaded")

    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    monkeypatch.setattr(main, "DATA_MODE", "mock")
    for _ in range(2):
        client.post("/chat", json={"question": "Swiggy status?"})
    assert len(calls) == 2


def test_cached_answers_outlive_the_demo_cap(counting_agent, monkeypatch):
    monkeypatch.setattr(agent, "DEMO_MODE", True)
    monkeypatch.setattr(main, "DEMO_DAILY_LIMIT", 1)
    monkeypatch.setattr(main, "_demo_usage", {"day": "", "count": 0})
    client.post("/chat", json={"question": "When is my Razorpay interview?"})  # uses the only slot
    repeat = client.post("/chat", json={"question": "When is my Razorpay interview?"}).json()
    new = client.post("/chat", json={"question": "Any offers?"}).json()
    assert repeat["cached"] is True and repeat["answer"] == "Answer 1"
    assert new["status"] == "limited"
    assert counting_agent == ["When is my Razorpay interview?"]


# ---- rate limiter ----

def test_bucket_allows_a_burst_then_refills():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=2, per_minute=6, clock=clock)  # one token every 10s
    assert limiter.take("ip") == 0 and limiter.take("ip") == 0
    wait = limiter.take("ip")
    assert wait == pytest.approx(10)
    clock.now += 10
    assert limiter.take("ip") == 0


def test_clients_have_separate_buckets():
    limiter = TokenBucketLimiter(capacity=1, per_minute=1, clock=FakeClock())
    assert limiter.take("a") == 0
    assert limiter.take("a") > 0
    assert limiter.take("b") == 0


def test_idle_clients_are_forgotten_when_the_table_is_full():
    clock = FakeClock()
    limiter = TokenBucketLimiter(capacity=1, per_minute=60, clock=clock, max_clients=2)
    limiter.take("a")
    limiter.take("b")
    clock.now += 5  # both buckets refilled completely (1 token at 1/s)
    limiter.take("c")
    assert set(limiter._buckets) == {"c"}


def test_api_answers_429_with_retry_after(monkeypatch, counting_agent):
    monkeypatch.setattr(main, "limiter", TokenBucketLimiter(capacity=2, per_minute=1))
    codes = [client.post("/chat", json={"question": f"q{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    response = client.post("/chat/stream", json={"question": "q3"})
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) >= 1
    assert len(counting_agent) == 2  # a limited request never reaches the model
