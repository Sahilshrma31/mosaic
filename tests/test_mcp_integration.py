"""Integration test: the real MCP servers, started as subprocesses over stdio, on mock data.

Every other test fakes the tool hub. This one runs gmail_server.py and notion_server.py for
real, so a broken tool schema, a missing read-only annotation or a change in the evidence
fields fails here instead of in production. No Gemini call is made. Takes a few seconds,
because it starts two Python processes.
"""

import asyncio

import agent


async def _exercise_hub() -> dict:
    """Start the hub once and collect everything the assertions need."""
    hub = agent.ToolHub(data_mode="mock")
    await hub.start()
    try:
        return {
            "offered": sorted(declaration.name for declaration in hub.declarations),
            "needs_approval": sorted(hub._needs_approval),
            "ready": hub.ready,
            "swiggy": await hub.call("search_emails", {"query": "swiggy application"}),
            "applied": await hub.call("query_notion", {"database": "applications", "status": "applied"}),
            "bad_database": await hub.call("query_notion", {"database": "grades"}),
            "write_via_llm_path": await hub.call("update_application_status", {"row_id": "app_003", "status": "Offer"}),
            "approved_write": await hub.run_approved("update_application_status",
                                                     {"row_id": "app_003", "status": "Rejected"}),
        }
    finally:
        await hub.stop()


def test_real_mcp_servers_end_to_end():
    seen = asyncio.run(_exercise_hub())

    # Discovery: the LLM is offered only the read-only tools; the write tool is held back.
    assert seen["ready"]
    assert seen["offered"] == ["query_notion", "search_emails"]
    assert seen["needs_approval"] == ["update_application_status"]

    # Gmail server: ranked results carrying the evidence fields the citation registry needs.
    mails = seen["swiggy"]["result"]
    assert mails[0]["id"] == "msg_005"  # the rejection, above the Swiggy food promo
    assert {"source", "id", "title", "url", "date"} <= mails[0].keys() and mails[0]["source"] == "gmail"

    # Notion server: filtered rows, with the row's name and key date as title and date.
    rows = seen["applied"]["result"]
    assert rows and all(row["status"] == "Applied" and row["source"] == "notion" for row in rows)
    assert {"company", "title", "date"} <= rows[0].keys()

    # A bad argument comes back as an error the model can read, not a crash.
    assert "error" in seen["bad_database"]

    # The write tool can't be reached through the model's path...
    assert "Unknown tool" in seen["write_via_llm_path"]["error"]
    # ...only through an approval, and sample data is never really changed.
    assert seen["approved_write"] == {"result": [{"saved": False}]}


def _child_pid(script: str) -> int:
    """The pid of this process's child running `script` (an MCP server subprocess)."""
    import os
    import subprocess

    children = subprocess.run(["pgrep", "-P", str(os.getpid())], capture_output=True, text=True).stdout.split()
    for pid in children:
        command = subprocess.run(["ps", "-ww", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout
        if script in command:
            return int(pid)
    raise AssertionError(f"no child process runs {script}")


async def _crash_gmail_server_and_search() -> dict:
    import os
    import signal

    hub = agent.ToolHub(data_mode="mock")
    await hub.start()
    try:
        os.kill(_child_pid("gmail_server.py"), signal.SIGKILL)  # the server dies mid-session
        await asyncio.sleep(0.3)
        # Two concurrent calls hit the dead server: it must be restarted once, not twice.
        first, second = await asyncio.gather(
            hub.call("search_emails", {"query": "swiggy"}), hub.call("search_emails", {"query": "razorpay"})
        )
        notion = await hub.call("query_notion", {"database": "tasks"})
        return {"first": first, "second": second, "notion": notion, "restarts": hub.restarts}
    finally:
        await hub.stop()


def test_a_crashed_server_is_restarted_and_the_call_retried():
    seen = asyncio.run(_crash_gmail_server_and_search())
    assert seen["restarts"] == 1
    assert "msg_005" in {mail["id"] for mail in seen["first"]["result"]}  # the call was retried and answered
    assert {"msg_003", "msg_004"} <= {mail["id"] for mail in seen["second"]["result"]}
    assert seen["notion"]["result"]  # the other server was never affected


def test_the_app_boots_with_its_servers_and_reports_ready(monkeypatch):
    """The real startup path: FastAPI's lifespan creates the tables and starts the MCP servers."""
    from fastapi.testclient import TestClient

    import main

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")  # readiness also needs a key; no call is made
    monkeypatch.setattr(main, "hub", agent.ToolHub(data_mode="mock"))
    with TestClient(main.app) as client:  # `with` runs the lifespan: startup now, shutdown on exit
        response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["checks"] == {"mcp": True, "gemini_key": True, "database": True}
