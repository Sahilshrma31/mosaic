"""Logging for Mosaic: one request id per question, plain text locally and JSON in production.

Every log line carries the id of the question it belongs to, so the Gemini calls, tool calls
and errors of one slow or failed answer can be pulled out of a busy log with one filter. The id
lives in a ContextVar: asyncio copies the context into every task it creates, so the id set by
the HTTP handler is still visible deep inside the agent loop without passing it around.

LOG_FORMAT=json (set on the server) prints one JSON object per line, which log platforms can
search by field ("request_id", "model", "latency_ms"). The default text format is for reading
in a terminal.
"""

import json
import logging
import os
import sys
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

request_id: ContextVar[str] = ContextVar("request_id", default="-")


def new_request_id() -> str:
    """Start a new question: create a short id and make it the current one for this task."""
    rid = uuid.uuid4().hex[:12]
    request_id.set(rid)
    return rid


class _RequestIdFilter(logging.Filter):
    """Stamps every record with the current request id, so formatters can print it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


class _JsonFormatter(logging.Formatter):
    """One JSON object per line. Structured values passed as extra={"fields": {...}} become keys."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging() -> None:
    """Configure the "mosaic" loggers once. Safe to call again (e.g. from tests and scripts)."""
    logger = logging.getLogger("mosaic")
    if logger.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_RequestIdFilter())
    if os.getenv("LOG_FORMAT") == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s [%(request_id)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    logger.propagate = False
