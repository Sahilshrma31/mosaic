import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.datastructures import MutableHeaders

import agent
import answer_cache
import memory
import tools
from agent import AgentReply, ToolHub, run_agent
from observability import request_id, setup_logging
from ratelimit import TokenBucketLimiter

setup_logging()
log = logging.getLogger("mosaic.api")

# Pass the app's MOSAIC_DATA (from the environment, or .env loaded by agent.py) on to the MCP
# servers explicitly: the SDK gives subprocesses only a minimal environment, so a value set on
# the host (e.g. MOSAIC_DATA=mock on Render) would otherwise never reach them.
hub = ToolHub(data_mode=os.getenv("MOSAIC_DATA"))
DATA_MODE = "live" if os.getenv("MOSAIC_DATA") == "live" else "mock"


def _today() -> date | None:
    """The date the agent treats as today: MOSAIC_TODAY if set, else 24 Oct 2026 on mock data.

    On live data it's None, meaning the real date. On mock data a real date would make every
    planted deadline look long past, so the public demo would seem broken a week after launch.
    """
    if os.getenv("MOSAIC_TODAY"):
        return date.fromisoformat(os.environ["MOSAIC_TODAY"])
    return tools.MOCK_TODAY if DATA_MODE == "mock" else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the memory tables and start the MCP servers once when the app boots.

    Code before `yield` runs at startup, code after it at shutdown. Every request in
    between reuses the same open connections instead of launching new server processes.
    """
    memory.init()
    if not os.getenv("GEMINI_API_KEY"):
        log.error("GEMINI_API_KEY is not set: every question will fail until it is (see /readyz)")
    await hub.start()
    log.info("mosaic ready: data=%s demo=%s", DATA_MODE, agent.DEMO_MODE)
    yield
    await hub.stop()


# A request id a client may send us (e.g. a load balancer's); anything else is replaced.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Browser security headers for every response. The CSP only allows this site's own scripts,
# Google Fonts and same-origin fetches, so even if some text slipped past the safe renderer,
# an injected <script> or a request to an attacker's server would be blocked by the browser.
# 'unsafe-inline' is for styles only (the landing page sets a few style values from JS).
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
# FastAPI's /docs page loads Swagger UI from a CDN, which the CSP above would block.
_NO_CSP_PATHS = ("/docs", "/redoc", "/openapi.json")


class RequestContextMiddleware:
    """Gives every request an id, adds security headers, and logs one access line per request.

    Written as plain ASGI rather than with @app.middleware("http") because it must not get in
    the way of /chat/stream: it only edits the response's start message and passes every body
    chunk straight through, so streamed events still reach the browser one by one. Its timing
    covers the whole response, stream included.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")
        rid = incoming if _VALID_REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        path = scope["path"]
        started = time.perf_counter()
        status = 500

        async def send_with_headers(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = rid
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                if not path.startswith(_NO_CSP_PATHS):
                    headers.setdefault("Content-Security-Policy", CSP)
                if scope.get("scheme") == "https":
                    headers.setdefault("Strict-Transport-Security", "max-age=31536000")
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            if not path.startswith("/static") and path not in ("/healthz", "/readyz"):
                elapsed_ms = round((time.perf_counter() - started) * 1000)
                log.info("%s %s -> %d in %dms", scope["method"], path, status, elapsed_ms,
                         extra={"fields": {"method": scope["method"], "path": path, "status": status,
                                           "latency_ms": elapsed_ms}})
            request_id.reset(token)


app = FastAPI(title="Mosaic", lifespan=lifespan)
app.add_middleware(RequestContextMiddleware)

STATIC_DIR = Path(__file__).parent / "static"
INDEX_PAGE = STATIC_DIR / "index.html"
CHAT_PAGE = STATIC_DIR / "chat.html"

# "no-cache" doesn't mean "never cache": the browser keeps its copy but asks the server on
# every load whether the file changed (a cheap 304 reply if not). Without it, the browser kept
# running an old chat.js after a rebuild, so new features silently didn't show up.
NO_CACHE = {"Cache-Control": "no-cache"}


class NoCacheStaticFiles(StaticFiles):
    """StaticFiles that adds Cache-Control: no-cache to every response."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers.update(NO_CACHE)
        return response


# Serves the compiled frontend (chat.js and home.js, built from frontend/*.ts with `npm run build`).
app.mount("/static", NoCacheStaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    """Serve the landing page."""
    return FileResponse(INDEX_PAGE, headers=NO_CACHE)


@app.get("/chat")
def chat_page():
    """Serve the full-screen chat app (GET; asking a question is POST /chat/stream). Served from
    the same server as the API (same origin), so the page's fetch() calls need no CORS setup."""
    return FileResponse(CHAT_PAGE, headers=NO_CACHE)


@app.get("/config")
def config() -> dict:
    """What the chat page needs to describe itself: sample or live data, and the pinned "today".

    e.g. {"data": "mock", "demo": true, "today": "2026-10-24"}; today is null on live data.
    """
    today = _today()
    return {"data": DATA_MODE, "demo": agent.DEMO_MODE, "today": today.isoformat() if today else None}


@app.get("/healthz")
def healthz() -> dict:
    """Liveness: the process is up and serving HTTP. Cheap, so a platform can poll it often."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> JSONResponse:
    """Readiness: can this instance answer questions right now? 503 until the MCP servers are
    connected, if the database can't be read, or if there's no Gemini API key, so a load
    balancer sends traffic elsewhere and a misconfigured deploy is caught before users are."""
    checks = {"mcp": hub.ready, "gemini_key": bool(os.getenv("GEMINI_API_KEY"))}
    try:
        memory.ping()
        checks["database"] = True
    except Exception:
        log.exception("readiness: database check failed")
        checks["database"] = False
    ready = all(checks.values())
    return JSONResponse({"ready": ready, "checks": checks}, status_code=200 if ready else 503)


class ChatRequest(BaseModel):
    """Request body for POST /chat, e.g. {"question": "What about Round 2?", "conversation_id": "..."}.

    FastAPI validates incoming JSON against this model and rejects a bad body with a 422 error,
    before any LLM call is made. `conversation_id` is created by the page for each chat;
    questions with the same id share short-term memory.
    """

    question: str = Field(max_length=1000)  # long enough for any real question, caps token waste
    conversation_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        """A question of only spaces would still cost a model call, so it's rejected here."""
        if not value.strip():
            raise ValueError("question must not be empty")
        return value


class Source(BaseModel):
    """One cited source. `n` matches the [n] in the answer text."""

    n: int
    id: str | None = None  # the mail / Notion page id (mock data: msg_00x, app_00x, task_00x)
    source: str  # "gmail" or "notion"
    title: str
    url: str | None = None
    date: str | None = None


class TraceStep(BaseModel):
    """One tool call the agent made, e.g. round 1, search_emails(query='swiggy'), 2 results."""

    round: int
    call: str
    result: str
    ms: int | None = None  # how long the tool took (None for the agent's own tools, like plan)


class ActionEvidence(BaseModel):
    """The mail a proposed update is based on, taken from the evidence, not written by the model."""

    title: str | None = None
    # `from` is a Python keyword, so the field has another name and JSON keeps "from".
    sender: str | None = Field(default=None, alias="from", serialization_alias="from")
    date: str | None = None
    url: str | None = None


class ProposedAction(BaseModel):
    """A tracker update waiting for the student's approval, e.g. Swiggy: Applied -> Rejected."""

    id: str
    title: str
    from_status: str
    to_status: str
    evidence: ActionEvidence | None = None


class Usage(BaseModel):
    """What the answer cost: model rounds, tool calls and Gemini tokens."""

    rounds: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class ChatResponse(BaseModel):
    """Response body for POST /chat.

    e.g. {"answer": "Rejected [1]. Notion still says Applied [2].", "sources": [...],
    "plan": [], "trace": [...]}. The page turns each [n] into a link to sources[n].
    """

    answer: str
    sources: list[Source] = []
    plan: list[str] = []
    trace: list[TraceStep] = []
    model: str = ""  # the Gemini model that produced the answer
    actions: list[ProposedAction] = []  # tracker updates shown with approve / decline buttons
    status: str = "ok"  # ok, incomplete, overloaded, timeout or limited (see AgentReply)
    usage: Usage = Usage()
    elapsed_ms: int = 0
    cached: bool = False


# The public demo runs on a free Gemini quota (~80 requests a day, 2-4 per question), so it
# answers at most this many questions per day; after that it explains instead of failing.
DEMO_DAILY_LIMIT = int(os.getenv("MOSAIC_DEMO_DAILY_LIMIT", "15"))
DEMO_LIMIT_MESSAGE = (
    "The public demo has answered its {limit} questions for today: it runs on a free AI quota. "
    "Please come back tomorrow."
)
_demo_usage: dict[str, Any] = {"day": "", "count": 0}


def _take_demo_slot() -> bool:
    """Count one question against today's demo limit. Returns False once the limit is reached.

    The counter lives in memory, so it resets when Render restarts the free instance; it's a
    soft guard against someone burning the quota in one sitting, while the separate demo API
    key's own quota is the hard limit. Check-and-increment has no `await` in between, so two
    concurrent requests can't both take the last slot.
    """
    today = datetime.now(UTC).date().isoformat()
    if _demo_usage["day"] != today:
        _demo_usage.update(day=today, count=0)
    if _demo_usage["count"] >= DEMO_DAILY_LIMIT:
        return False
    _demo_usage["count"] += 1
    return True


# Questions per client: a burst of RATE_LIMIT_BURST, refilled at RATE_LIMIT_PER_MIN a minute.
limiter = TokenBucketLimiter(
    capacity=int(os.getenv("MOSAIC_RATE_LIMIT_BURST", "5")),
    per_minute=float(os.getenv("MOSAIC_RATE_LIMIT_PER_MIN", "5")),
)


def rate_limited(request: Request) -> None:
    """FastAPI dependency for the endpoints that spend model quota: 429 when a client is too fast.

    The client is its IP address. Behind a proxy (Render), uvicorn must run with
    --proxy-headers so request.client is the visitor's address and not the proxy's.
    """
    client = request.client.host if request.client else "unknown"
    wait_s = limiter.take(client)
    if wait_s:
        log.warning("rate limited %s for %.0fs", client, wait_s)
        raise HTTPException(
            status_code=429,
            detail="You're asking questions faster than this demo allows. Please wait a moment.",
            headers={"Retry-After": str(max(1, round(wait_s)))},
        )


def _cache_key(request: "ChatRequest") -> str | None:
    """The answer-cache key for this question, or None when a fresh answer is required.

    Only on sample data (live mail and Notion change), and only for the first question of a
    chat: a follow-up like "what about Round 2?" means something different in every chat.
    """
    if DATA_MODE != "mock":
        return None
    if request.conversation_id and memory.recent_history(request.conversation_id):
        return None
    return answer_cache.make_key(request.question, _today(), memory.all_facts())


async def _ask(request: "ChatRequest", on_event=None) -> AgentReply:
    """Answer one question for /chat and /chat/stream: from the cache, or with the agent.

    A cached answer is still saved to the chat's history, so a follow-up question works
    exactly as if the agent had just answered. The demo's daily cap only counts questions
    that reach the model: cached answers stay available after the cap is reached.
    """
    key = _cache_key(request)
    if key and (hit := answer_cache.cache.get(key)):
        started = time.perf_counter()
        if request.conversation_id:
            await memory.write(memory.add_turn, request.conversation_id, request.question, hit.answer, hit.sources)
        reply = replace(hit, cached=True, elapsed_ms=round((time.perf_counter() - started) * 1000))
        await memory.write(memory.record_run, status="ok", model=reply.model, latency_ms=reply.elapsed_ms, cached=True)
        log.info("answered from cache", extra={"fields": {"cached": True}})
        return reply
    if agent.DEMO_MODE and not _take_demo_slot():
        return AgentReply(DEMO_LIMIT_MESSAGE.format(limit=DEMO_DAILY_LIMIT), status="limited")
    reply = await run_agent(request.question, hub, request.conversation_id, today=_today(), on_event=on_event)
    if key and reply.status == "ok" and not reply.actions:
        answer_cache.cache.put(key, reply)
    return reply


def _response(reply: AgentReply) -> dict:
    """An AgentReply as the JSON the page reads (by_alias keeps the evidence's "from" key)."""
    return ChatResponse(**asdict(reply)).model_dump(by_alias=True)


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(rate_limited)])
async def chat(request: ChatRequest):
    """Answer the user's question with the agent loop over their Gmail and Notion data.

    This route only handles HTTP: validating the request and shaping the response.
    All agent logic lives in agent.py, so the agent can change without touching this file.
    It's `async def` because run_agent awaits the LLM and the MCP servers; while one
    question waits on them, the server keeps handling other requests.
    """
    return _response(await _ask(request))


def _sse(event: dict) -> str:
    """Format one Server-Sent Event: a `data:` line with JSON, ended by a blank line."""
    return f"data: {json.dumps(event, default=str)}\n\n"


@app.post("/chat/stream", dependencies=[Depends(rate_limited)])
async def chat_stream(request: ChatRequest):
    """Same answer as /chat, but streams the agent's progress while it works (Server-Sent Events).

    One question can take 20-60 seconds, so instead of a blank wait the page receives events
    as they happen ("thinking", every tool call as a "step", "retry" on a model fallback) and
    finally one "answer" event shaped like ChatResponse, or an "error" event.

    How: the answer runs as a background task and pushes each event into a queue through its
    on_event callback; this generator takes them out of the queue and sends them on. If the
    browser disconnects (tab closed, Stop clicked), the task is cancelled so it stops spending
    LLM quota. /chat stays as it is: the evals and tests call it.
    """

    async def events():
        queue: asyncio.Queue[dict | None] = asyncio.Queue()
        task = asyncio.create_task(_ask(request, on_event=queue.put))
        task.add_done_callback(lambda _: queue.put_nowait(None))  # None = no more progress events
        try:
            while (event := await queue.get()) is not None:
                yield _sse(event)
            yield _sse({"type": "answer", **_response(task.result())})
        except Exception:
            log.exception("streamed answer failed")
            yield _sse({"type": "error", "text": "Something went wrong while answering. Please try again."})
        finally:
            task.cancel()  # no-op when finished; stops the agent if the client went away

    # X-Accel-Buffering: stops proxies (like the one in front of Render) from holding events back.
    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


class ActionDecision(BaseModel):
    """Request body for POST /actions/{id}: the chat it belongs to, and the student's answer."""

    conversation_id: str = Field(max_length=64)
    approve: bool


class ActionResult(BaseModel):
    state: str  # applied, rejected, stale or failed
    message: str


@app.post("/actions/{action_id}", response_model=ActionResult, dependencies=[Depends(rate_limited)])
async def decide_action(action_id: str, decision: ActionDecision):
    """Apply or decline a proposed tracker update. This route is the only way anything gets written.

    The LLM can't reach it: the page calls it only when the student clicks a button. The body
    names no row or status, only the id of an update the server already holds.
    """
    result = await agent.decide_action(action_id, decision.conversation_id, decision.approve, hub)
    if result is None:
        raise HTTPException(status_code=409, detail="This update has expired or was already decided.")
    return ActionResult(**result)


class Fact(BaseModel):
    id: int
    fact: str


def _no_memory_in_demo() -> None:
    """Long-term memory is personal: the public demo neither shows nor changes it."""
    if agent.DEMO_MODE:
        raise HTTPException(status_code=404)


@app.get("/memories", response_model=list[Fact], dependencies=[Depends(_no_memory_in_demo)])
def memories():
    """Every long-term fact Mosaic has saved, so the user can see what it remembers."""
    return memory.fact_items()


@app.delete("/memories/{fact_id}", status_code=204, dependencies=[Depends(_no_memory_in_demo)])
def forget(fact_id: int):
    """Forget one long-term fact. It stops appearing in the system prompt from the next question.

    Only the student can reach this, by clicking in the page: the model has no "forget" tool,
    so a mail can't talk it into erasing what the student told it.
    """
    if not memory.forget(fact_id):
        raise HTTPException(status_code=404, detail="No such memory.")
    answer_cache.cache.clear()  # cached answers were built with the old facts


class ConversationMessage(BaseModel):
    role: str  # user or assistant
    content: str
    sources: list[Source] = []


class ConversationSummary(BaseModel):
    id: str
    title: str  # the chat's first question
    updated_at: str
    turns: int


# A chat id from the page: crypto.randomUUID(), so letters, digits and dashes.
CONVERSATION_ID = PathParam(..., pattern=r"^[A-Za-z0-9_-]{1,64}$")


@app.get("/conversations/{conversation_id}", response_model=list[ConversationMessage])
def get_conversation(conversation_id: str = CONVERSATION_ID):
    """One chat's messages, so the page can show it again after a reload.

    Open in the demo too: a chat id is a random UUID that only its own browser knows, which
    makes it the key to that one chat and nothing else (there's no way to list other ids).
    """
    messages = memory.conversation(conversation_id)
    if not messages:
        raise HTTPException(status_code=404, detail="No such conversation.")
    return messages


@app.get("/conversations", response_model=list[ConversationSummary], dependencies=[Depends(_no_memory_in_demo)])
def list_conversations():
    """The latest chats, for the side panel. Hidden in the demo, where it would show every
    visitor's questions to every other visitor."""
    return memory.recent_conversations()


@app.get("/stats")
def stats(hours: int = Query(default=24, ge=1, le=720)) -> dict:
    """Operational metrics for the last `hours`: volume, outcomes, p50/p95 latency, tokens.

    Built from the `runs` table, which holds no question text or chat ids, so it's safe to
    expose: it describes how the system behaves, not what anyone asked.
    """
    return memory.run_stats(hours)
