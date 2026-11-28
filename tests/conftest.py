"""Shared test setup, loaded by pytest before any test file.

Forces mock data, so the tests never call the real Gmail or Notion APIs and always see the
same 40 mails with known answers. It must run before `tools` is imported, because tools reads
MOSAIC_DATA at import time; load_dotenv() never overrides a variable that is already set, so
the "live" value in .env doesn't win.
"""

import os

import pytest

os.environ["MOSAIC_DATA"] = "mock"

import memory  # noqa: E402  (imported after MOSAIC_DATA is set on purpose)


@pytest.fixture(autouse=True)
def isolated_memory(tmp_path, monkeypatch):
    """Every test gets its own empty SQLite file, never the real mosaic.db.

    Automatic, not opt-in: run_agent records metrics for every question, and the API writes
    chat history, so any test that reaches them would otherwise write into the student's
    real database (or fail on a missing table).
    """
    monkeypatch.setattr(memory, "DB_FILE", tmp_path / "test.db")
    memory.init()
    return memory


@pytest.fixture(autouse=True)
def fresh_process_state():
    """Empty the answer cache and the rate limiter before every test.

    Both live in the server process for its whole life, so without this one test's cached
    answer or used-up rate limit would leak into the next test and change its result.
    """
    import answer_cache
    import main

    answer_cache.cache.clear()
    main.limiter.reset()


@pytest.fixture
def temp_memory(isolated_memory):
    """The memory module, pointed at this test's temporary database (for tests that use it)."""
    return isolated_memory
