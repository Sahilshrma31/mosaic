"""Tests for the production plumbing: request ids, security headers, health checks, metrics,
deadlines and the model fallback on network errors. No Gemini calls."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import agent
import main
import memory
from agent import AgentReply, ToolHub

client = TestClient(main.app)


# ---- request ids and headers ----

def test_every_response_gets_a_request_id_and_security_headers():
    response = client.get("/healthz")
    assert response.json() == {"status": "ok"}
    assert len(response.headers["X-Request-ID"]) == 12
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]


def test_a_valid_incoming_request_id_is_kept_and_a_bad_one_replaced():
    assert client.get("/healthz", headers={"X-Request-ID": "lb-abc_123"}).headers["X-Request-ID"] == "lb-abc_123"
    replaced = client.get("/healthz", headers={"X-Request-ID": "bad id\n"}).headers["X-Request-ID"]
    assert replaced != "bad id\n" and len(replaced) == 12


def test_api_docs_are_not_broken_by_the_csp():
    response = client.get("/docs")
    assert response.status_code == 200
    assert "Content-Security-Policy" not in response.headers  # Swagger UI loads from a CDN


def test_the_pages_carry_the_csp():
    for path in ("/", "/chat"):
        assert "frame-ancestors 'none'" in client.get(path).headers["Content-Security-Policy"]


# ---- health checks ----

def test_readyz_is_503_until_the_mcp_servers_are_connected(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    response = client.get("/readyz")  # the test client never runs the lifespan, so no servers
    assert response.status_code == 503
    assert response.json()["checks"] == {"mcp": False, "gemini_key": True, "database": True}
    monkeypatch.setattr(main.hub, "_route", {"search_emails": object()})
    assert client.get("/readyz").status_code == 200


def test_readyz_is_503_without_a_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(main.hub, "_route", {"search_emails": object()})
    response = client.get("/readyz")
    assert response.status_code == 503 and response.json()["checks"]["gemini_key"] is False


# ---- input validation ----

@pytest.mark.parametrize("body", [
    {"question": "   "},
    {"question": "Hi", "conversation_id": "has spaces"},
    {"question": "Hi", "conversation_id": "../../etc"},
])
def test_bad_chat_requests_are_rejected_before_any_model_call(body):
    assert client.post("/chat", json=body).status_code == 422


# ---- metrics ----

def test_percentiles_use_the_nearest_rank():
    values = list(range(1, 101))  # 1..100
    assert memory._percentile(values, 0.50) == 50
    assert memory._percentile(values, 0.95) == 95
    assert memory._percentile([7], 0.95) == 7
    assert memory._percentile([], 0.5) is None


def test_stats_summarise_runs():
    for latency in (1000, 2000, 3000, 4000):
        memory.record_run(status="ok", model="m1", latency_ms=latency, rounds=2, tool_calls=3,
                          input_tokens=100, output_tokens=20)
    memory.record_run(status="timeout", model="", latency_ms=150_000)
    memory.record_run(status="ok", model="m1", latency_ms=3, cached=True)

    stats = client.get("/stats").json()
    assert stats["questions"] == 6
    assert stats["by_status"] == {"ok": 5, "timeout": 1}
    assert stats["error_rate"] == round(1 / 6, 3)
    assert stats["cache_hits"] == 1
    # Percentiles cover real answers only: not the timeout, not the 3ms cache hit.
    assert stats["latency_ms"] == {"p50": 2000, "p95": 4000, "max": 4000}
    assert stats["avg_rounds"] == 2 and stats["avg_tool_calls"] == 3
    assert stats["tokens"] == {"input": 400, "output": 80, "avg_per_answer": 120}


def test_stats_window_is_validated():
    assert client.get("/stats?hours=0").status_code == 422
    assert client.get("/stats?hours=721").status_code == 422


def test_usage_adds_up_tokens_including_thinking():
    usage = {"rounds": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}
    response = SimpleNamespace(usage_metadata=SimpleNamespace(
        prompt_token_count=1200, candidates_token_count=80, thoughts_token_count=300))
    agent._add_usage(usage, response)
    agent._add_usage(usage, SimpleNamespace(usage_metadata=None))  # missing metadata is fine
    assert usage == {"rounds": 2, "tool_calls": 0, "input_tokens": 1200, "output_tokens": 380}


def test_every_question_is_recorded_with_its_latency(monkeypatch):
    async def fake_loop(question, model, hub, history, today=None, on_event=None, conversation_id=None):
        return AgentReply(answer="ok", model=model, usage={"rounds": 2, "tool_calls": 1,
                                                           "input_tokens": 500, "output_tokens": 50})

    monkeypatch.setattr(agent, "_run_loop", fake_loop)
    reply = asyncio.run(agent.run_agent("Hi", hub=None))
    assert reply.elapsed_ms >= 0
    stats = memory.run_stats()
    assert stats["questions"] == 1 and stats["by_model"] == {agent.MODELS[0]: 1}
    assert stats["tokens"]["input"] == 500


def test_a_crash_is_recorded_as_an_error_and_still_raised(monkeypatch):
    async def broken_loop(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(agent, "_run_loop", broken_loop)
    with pytest.raises(RuntimeError):
        asyncio.run(agent.run_agent("Hi", hub=None))
    assert memory.run_stats()["by_status"] == {"error": 1}


# ---- deadlines and fallbacks ----

def test_a_slow_question_hits_the_deadline(monkeypatch):
    async def slow_loop(*args, **kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(agent, "_run_loop", slow_loop)
    monkeypatch.setattr(agent, "QUESTION_TIMEOUT_S", 0.05)
    reply = asyncio.run(agent.run_agent("Hi", hub=None))
    assert reply.status == "timeout" and reply.answer == agent.TIMEOUT_MESSAGE
    assert memory.run_stats()["by_status"] == {"timeout": 1}


def test_a_network_timeout_moves_to_the_next_model(monkeypatch):
    attempts = []

    async def flaky_loop(question, model, hub, history, today=None, on_event=None, conversation_id=None):
        attempts.append(model)
        if model == "first":
            raise httpx.ReadTimeout("Google didn't answer")
        return AgentReply(answer="ok", model=model)

    monkeypatch.setattr(agent, "MODELS", ["first", "second"])
    monkeypatch.setattr(agent, "_run_loop", flaky_loop)
    reply = asyncio.run(agent.run_agent("Hi", hub=None))
    assert attempts == ["first", "second"] and reply.model == "second"


def test_every_model_failing_gives_an_overloaded_reply(monkeypatch):
    async def down(*args, **kwargs):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(agent, "MODELS", ["a", "b"])
    monkeypatch.setattr(agent, "_run_loop", down)
    reply = asyncio.run(agent.run_agent("Hi", hub=None))
    assert reply.status == "overloaded" and reply.answer == agent.OVERLOADED_MESSAGE


def test_a_hung_tool_call_times_out_into_an_error_the_model_can_read(monkeypatch):
    class HungServer:
        async def call_tool(self, name, args):
            await asyncio.sleep(5)

    monkeypatch.setattr(agent, "TOOL_TIMEOUT_S", 0.05)
    hub = ToolHub()
    hub._route = {"search_emails": "gmail_server.py"}
    hub._servers = {"gmail_server.py": SimpleNamespace(client=HungServer())}
    result = asyncio.run(hub.call("search_emails", {"query": "swiggy"}))
    assert "timed out" in result["error"]


def test_a_stopped_question_is_recorded_as_cancelled_not_as_an_error(monkeypatch):
    async def slow_loop(*args, **kwargs):
        await asyncio.sleep(5)

    async def ask_then_stop():
        task = asyncio.create_task(agent.run_agent("Hi", hub=None))
        await asyncio.sleep(0.05)
        task.cancel()  # what the server does when the browser stops reading the stream
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(agent, "_run_loop", slow_loop)
    asyncio.run(ask_then_stop())
    stats = memory.run_stats()
    assert stats["by_status"] == {"cancelled": 1}
    assert stats["error_rate"] == 0.0


def test_a_server_that_cannot_restart_gives_a_readable_error(monkeypatch):
    """If the dead server can't be started again, the model gets an error message, not a crash,
    and a second failure within the cooldown doesn't relaunch it in a tight loop."""
    from mcp.shared.exceptions import MCPError
    from mcp_types import CONNECTION_CLOSED

    class DeadClient:
        async def call_tool(self, name, args):
            raise MCPError(code=CONNECTION_CLOSED, message="Connection closed")

    class BrokenServer:
        def __init__(self, script, env):
            self.client = DeadClient()

        async def open(self):
            raise RuntimeError("the server crashes on start")

        async def close(self):
            pass

    monkeypatch.setattr(agent, "_ServerConnection", BrokenServer)
    hub = ToolHub()
    hub._route = {"search_emails": "gmail_server.py"}
    hub._servers = {"gmail_server.py": BrokenServer("gmail_server.py", None)}
    hub._restart_locks = {"gmail_server.py": asyncio.Lock()}

    first = asyncio.run(hub.call("search_emails", {"query": "swiggy"}))
    second = asyncio.run(hub.call("search_emails", {"query": "swiggy"}))
    assert "unavailable right now" in first["error"] and "unavailable right now" in second["error"]
    assert hub.restarts == 0


# ---- cross-site requests ----

def test_a_cross_site_form_post_cannot_approve_an_update():
    """CSRF: another site can make the browser send a text/plain POST without a CORS preflight.
    FastAPI only reads JSON bodies sent as JSON, so such a request is rejected before any code runs."""
    body = '{"conversation_id": "chat-1", "approve": true}'
    response = client.post("/actions/some-id", content=body, headers={"Content-Type": "text/plain"})
    assert response.status_code == 422


def test_no_cross_origin_access_is_granted():
    """A JSON request from another site needs a CORS preflight, and the server grants none."""
    preflight = client.options("/actions/some-id", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert "access-control-allow-origin" not in preflight.headers
