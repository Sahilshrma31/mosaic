"""Tests for running one round's MCP tools concurrently. A scripted fake model asks for several
slow tools in one turn; no Gemini call is made."""

import asyncio
import time
from types import SimpleNamespace

from google.genai import types

import agent


def fake_response(calls=None, text=None):
    function_calls = [SimpleNamespace(id=str(i), name=name, args=args) for i, (name, args) in enumerate(calls or [])]
    content = types.Content(role="model", parts=[types.Part.from_text(text="thinking")])
    return SimpleNamespace(function_calls=function_calls, text=text, candidates=[SimpleNamespace(content=content)])


class SlowHub:
    """Each search takes the given time and returns one mail named after its query."""

    declarations: list = []

    def __init__(self, delays: dict[str, float]):
        self.delays = delays
        self.running = 0
        self.max_running = 0

    async def call(self, name, args):
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        await asyncio.sleep(self.delays[args["query"]])
        self.running -= 1
        query = args["query"]
        return {"result": [{"source": "gmail", "id": f"mail-{query}", "title": query, "url": f"https://mail/{query}"}]}


def run(monkeypatch, hub, script):
    replies = iter(script)

    async def generate_content(**_):
        return next(replies)

    monkeypatch.setattr(agent, "client", SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
        generate_content=generate_content))))
    return asyncio.run(agent.run_agent("Anything due?", hub))


def test_a_rounds_tools_run_at_the_same_time(monkeypatch):
    hub = SlowHub({"slow": 0.3, "medium": 0.2, "fast": 0.1})
    script = [
        fake_response([("search_emails", {"query": "slow"}), ("search_emails", {"query": "medium"}),
                       ("search_emails", {"query": "fast"})]),
        fake_response(text="Slow [1], medium [2], fast [3]."),
    ]
    started = time.perf_counter()
    reply = run(monkeypatch, hub, script)
    elapsed = time.perf_counter() - started

    assert hub.max_running == 3  # all three were in flight together
    assert elapsed < 0.5  # the slowest call (0.3s), not the sum (0.6s)
    # Cite numbers follow the order the model asked in, not the order the calls finished in.
    assert [source["title"] for source in reply.sources] == ["slow", "medium", "fast"]


def test_each_tool_call_is_timed_in_the_trace(monkeypatch):
    hub = SlowHub({"dbms": 0.05})
    script = [
        fake_response([("plan", {"sub_questions": ["When?"]}), ("search_emails", {"query": "dbms"})]),
        fake_response(text="Done."),
    ]
    reply = run(monkeypatch, hub, script)
    plan_step, search_step = reply.trace
    assert plan_step["ms"] is None  # the agent's own tools don't call a server
    assert search_step["ms"] >= 40
