"""Load test: many concurrent streamed questions through the real app, with the model and tools faked.

Gemini and the MCP servers are replaced by fakes that only wait (LLM_MS per model call, TOOL_MS
per tool call), so no quota is spent and the numbers measure Mosaic's own code: FastAPI, the
SSE stream, the agent loop, citation handling and the SQLite writes. Each question takes two
model rounds and one tool call, so with zero overhead it would take 2 * LLM_MS + TOOL_MS.

The interesting number is the overhead at high concurrency. The agent is async, so 100
questions waiting on the model at once should cost little more than one; anything blocking
the event loop (a slow synchronous call) would show up here as overhead that grows with load.

    .venv/bin/python scripts/loadtest.py                 # 1, 10, 50, 100 concurrent questions
    .venv/bin/python scripts/loadtest.py --levels 200    # a custom level
"""

import argparse
import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MOSAIC_DATA"] = "mock"
os.environ.setdefault("GEMINI_API_KEY", "load-test")  # never used: the client is faked

import httpx  # noqa: E402
from google.genai import types  # noqa: E402

import agent  # noqa: E402
import main  # noqa: E402
import memory  # noqa: E402
from ratelimit import TokenBucketLimiter  # noqa: E402

LLM_MS = 500
TOOL_MS = 200


def _response(calls=(), text=None):
    function_calls = [SimpleNamespace(id=str(i), name=name, args=args) for i, (name, args) in enumerate(calls)]
    content = types.Content(role="model", parts=[types.Part.from_text(text="thinking")])
    usage = SimpleNamespace(prompt_token_count=3000, candidates_token_count=120, thoughts_token_count=0)
    return SimpleNamespace(function_calls=function_calls, text=text, candidates=[SimpleNamespace(content=content)],
                           usage_metadata=usage)


async def fake_generate_content(*, model, contents, config):
    """Round 1 asks for a search, round 2 answers with a citation. Only waits, never calls Google."""
    await asyncio.sleep(LLM_MS / 1000)
    if any(part.function_response for part in contents[-1].parts or []):  # tool results are in: answer
        return _response(text="Swiggy rejected the application [1].")
    return _response([("search_emails", {"query": "swiggy application"})])


class FakeHub:
    declarations: list = []
    ready = True

    async def call(self, name, args):
        await asyncio.sleep(TOOL_MS / 1000)
        return {"result": [{"source": "gmail", "id": "msg_005", "title": "Swiggy update", "url": "https://mail/5",
                            "date": "2026-10-20", "from": "Swiggy Careers", "body": "Not moving forward."}]}


async def ask(client: httpx.AsyncClient, chat_id: str) -> float:
    started = time.perf_counter()
    async with client.stream("POST", "/chat/stream",
                             json={"question": "Status of my Swiggy application?", "conversation_id": chat_id}) as r:
        body = "".join([chunk async for chunk in r.aiter_text()])
    assert r.status_code == 200 and '"type": "answer"' in body, body[-300:]
    return (time.perf_counter() - started) * 1000


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(fraction * len(ordered)) - 1))]


async def run_level(concurrency: int) -> dict:
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://load", timeout=120) as client:
        started = time.perf_counter()
        latencies = await asyncio.gather(*(ask(client, f"load-{concurrency}-{i}") for i in range(concurrency)))
        wall = time.perf_counter() - started
    ideal = 2 * LLM_MS + TOOL_MS
    return {
        "concurrency": concurrency,
        "p50": percentile(latencies, 0.50),
        "p95": percentile(latencies, 0.95),
        "overhead_p95": percentile(latencies, 0.95) - ideal,
        "throughput": concurrency / wall,
    }


async def main_async(levels: list[int]) -> None:
    agent.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content)))
    main.hub = FakeHub()  # type: ignore[assignment]
    main.limiter = TokenBucketLimiter(capacity=10**6, per_minute=10**6)  # one test client sends everything
    main.DATA_MODE = "live"  # no answer cache: every question goes through the agent
    with tempfile.TemporaryDirectory() as tmp:
        memory.DB_FILE = Path(tmp) / "load.db"
        memory.init()
        print(f"model call {LLM_MS}ms, tool call {TOOL_MS}ms -> ideal answer time {2 * LLM_MS + TOOL_MS}ms\n")
        print(f"{'concurrent':>10} {'p50 ms':>8} {'p95 ms':>8} {'p95 overhead':>13} {'answers/s':>10}")
        for level in levels:
            r = await run_level(level)
            print(f"{r['concurrency']:>10} {r['p50']:>8.0f} {r['p95']:>8.0f} {r['overhead_p95']:>12.0f}ms "
                  f"{r['throughput']:>10.1f}")
        stats = memory.run_stats()
        print(f"\nrecorded {stats['questions']} runs, error rate {stats['error_rate']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concurrent streamed questions with a faked model and tools.")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 10, 50, 100])
    asyncio.run(main_async(parser.parse_args().levels))
