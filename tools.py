"""Data access behind the MCP servers: Gmail search and Notion queries.

gmail_server.py and notion_server.py expose these functions as MCP tools. MOSAIC_DATA in
.env picks the backend: "mock" (default) reads the local JSON files, whose correct answers
are known, which the evals rely on; "live" calls the real APIs. Both backends return the
same shapes, so neither the servers nor the agent know which one is in use.
"""

import json
import math
import os
import re
from datetime import date, datetime
from pathlib import Path

import notion_api  # also loads .env, so MOSAIC_DATA below is set even inside MCP subprocesses

DATA_DIR = Path(__file__).parent / "mock_data"
LIVE = os.getenv("MOSAIC_DATA", "mock") == "live"

# The mock data was written as if today were 24 Oct 2026: the Razorpay interview is "in four
# days", the Google registration "in two". Anything answering from the mock data (the public
# demo, the evals) pins "today" to this date, or every deadline would read as long past.
MOCK_TODAY = date(2026, 10, 24)


def _load(filename: str) -> list[dict]:
    """Read one mock JSON file from the mock_data folder and return its list of records."""
    with open(DATA_DIR / filename) as f:
        return json.load(f)


# Loaded once at import time, not on every tool call, so repeated searches stay fast.
EMAILS = _load("emails.json")
# Malicious mails for the prompt-injection evals. Kept out of the normal mock inbox, so the demo
# and the accuracy evals never see them; only a hub started with attack_mails=True loads them.
if os.getenv("MOSAIC_ATTACK_MAILS") == "1":
    EMAILS += _load("attack_emails.json")
NOTION_DATABASES = {
    "applications": _load("notion_applications.json"),
    "tasks": _load("notion_tasks.json"),
}


def words(text: str) -> set[str]:
    """Split text into lowercase whole words, so "os" matches "OS" but not "most" or "post"."""
    return set(re.findall(r"\w+", text.lower()))


def term(word: str) -> str:
    """Reduce a word to the form ranking compares, so word variants match each other.

    Truncation stemming: drop a plural "s", then keep the first 6 letters. "rejected",
    "rejection" and "rejects" all become "reject"; "registration" and "register" become
    "regist"; "internship" matches "intern". Short words (os, cn, ml, 26) are untouched. It
    occasionally merges unrelated words (e.g. "position" and "positive"), a cost that
    rarely matters for keyword search over an inbox, and it treats query and mail alike.
    """
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:6]


def terms(text: str) -> set[str]:
    return {term(word) for word in words(text)}


# Words that ask about the same thing in a student's inbox. Mails rarely use the word a student
# searches for: a rejection says "we regret" or "not moving forward", never "rejected". A query
# term pulls in its related terms at EXPANSION_WEIGHT, so an exact match still ranks first.
# Written for this domain (recruiting and coursework); see evals/retrieval_eval.py for the effect.
RELATED_WORDS = {
    "rejected": ["regret", "unfortunately", "proceeding", "forward"],
    "shortlisted": ["regret", "unfortunately", "proceeding", "forward"],
    "selected": ["offer", "delighted", "congratulations"],
    "salary": ["stipend"],
    "stipend": ["salary"],
    "exam": ["quiz", "test"],
    "quiz": ["exam", "test"],
    "test": ["quiz", "exam", "assessment"],
    "signup": ["register"],
    "deadline": ["due", "last"],
    "due": ["deadline", "last"],
    "lld": ["design"],
    "invite": ["invitation"],
    "invitation": ["invite"],
    "submit": ["submission"],
    "submission": ["submit"],
    "extension": ["extended"],
    "extended": ["extension"],
}
RELATED_TERMS = {term(key): {term(word) for word in related} for key, related in RELATED_WORDS.items()}
EXPANSION_WEIGHT = 0.5


def search_words(query: str) -> list[str]:
    """The words to search a mail server for: the query's own words, then their related words.

    Used for live Gmail, whose search matches whole words only: a student asking about a
    "rejection" also needs the candidates that say "regret". Query words come first, so a cap
    on candidates cuts related words before the student's own.
    """
    own = sorted(words(query))
    related = sorted({word for w in own for key, ws in RELATED_WORDS.items() if term(key) == term(w) for word in ws}
                     - set(own))
    return own + related


def rank(query: str, mails: list[dict], max_results: int) -> list[dict]:
    """Rank mails against the query and return the best `max_results`.

    A mail counts if it contains at least one query word (whole words, case-insensitive) in
    its sender, subject or body. Requiring every word instead made multi-word queries like
    "assignment submission deadline" return nothing at all.

    Scoring: each matched word adds its weight, and rare words weigh more (IDF, inverse
    document frequency). In "swiggy cred groww backend intern application", "swiggy" appears
    in 2 mails and "intern" in about 15, so a Swiggy mail is worth more than one more generic
    "intern" match. Counting every word equally let mails full of common words (job alerts,
    other companies' invites) fill the top results and push out the Swiggy rejection.

    Coverage: before the rest is filled by score, every query word gets at least one result
    that has it in the sender or subject, rarest word first. When the LLM packs several
    companies into one search, each company is guaranteed a slot, so none of them silently
    disappears. A mention in the body doesn't count as covering a word: the Razorpay invite
    says "Google Meet" in its body, and that must not take the slot of the Google test mail.

    Word variants match (see term()), and each query term also matches its related terms
    at half weight (RELATED_WORDS), so "rejection" finds a mail that says "we regret". Only
    the student's own terms get coverage slots: a related term never takes a guaranteed slot.

    Ties are broken newest first on purpose. When two mails disagree (a deadline of
    25 Oct in one mail, extended to 30 Oct in a later one), the latest information comes
    first, which helps the LLM pick the correct answer. Dates are compared as datetimes,
    not strings, because real mails carry different time zones.

    Shared by the mock and the live Gmail search, so both always rank the same way.
    """
    query_terms = terms(query)
    expanded = {t for q in query_terms for t in RELATED_TERMS.get(q, ())} - query_terms
    headlines = [terms(f"{mail['from']} {mail['subject']}") for mail in mails]
    mail_terms = [headline | terms(mail["body"]) for headline, mail in zip(headlines, mails, strict=True)]
    found_in = {t: sum(t in text for text in mail_terms) for t in query_terms | expanded}
    weight = {t: math.log(1 + len(mails) / count) * (EXPANSION_WEIGHT if t in expanded else 1)
              for t, count in found_in.items() if count}

    scored = []  # (score, date, index into mails, matched terms)
    for i, text in enumerate(mail_terms):
        matched = (query_terms | expanded) & text
        if matched:
            score = sum(weight[t] for t in matched)
            scored.append((score, datetime.fromisoformat(mails[i]["date"]), i, matched))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    def headline_has(p: int, t: str) -> bool:
        return t in headlines[scored[p][2]]

    picked: list[int] = []  # positions in `scored`
    for t in sorted(query_terms & weight.keys(), key=lambda t: weight[t], reverse=True):
        if len(picked) == max_results:
            break
        if any(headline_has(p, t) for p in picked):
            continue  # an already picked mail covers this term
        candidates = [p for p in range(len(scored)) if headline_has(p, t)]
        if candidates:  # the term only appears in mail bodies: let the score decide
            picked.append(candidates[0])
    for p in range(len(scored)):
        if len(picked) == max_results:
            break
        if p not in picked:
            picked.append(p)

    return [mails[scored[p][2]] for p in sorted(picked)]


def search_emails(query: str, max_results: int = 5) -> list[dict]:
    """Search the inbox and return the best-matching emails, ranked by relevance (see rank()).

    In live mode the candidates come from the real Gmail inbox (gmail_api.search); in mock
    mode from mock_data/emails.json. Returns at most `max_results` full email records (id,
    from, subject, date, labels, body, url). An empty list means no word matched, and the
    LLM can retry with different keywords.
    """
    if LIVE:
        import gmail_api  # imported only in live mode, so mock mode never needs a Gmail login

        return gmail_api.search(query, max_results)
    return rank(query, EMAILS, max_results)


def query_notion(database: str, status: str | None = None) -> list[dict]:
    """Return rows from one Notion database, optionally filtered by status.

    `database` must be "applications" (the internship tracker: company, role, status,
    applied date, notes) or "tasks" (the study planner: task, subject, due date, status).
    `status` is matched case-insensitively, e.g. "applied", "interview" or "not started".
    With no status, every row of the database is returned.

    In live mode the rows come from the Notion API on every call, so edits made in Notion
    show up immediately. Status is filtered here in Python rather than in the Notion query,
    because Notion's filters are case-sensitive and the LLM may send "applied" or "Applied".

    Raises ValueError for an unknown database name, and RuntimeError if the Notion API
    fails. The agent loop sends either error message back to the LLM instead of crashing.
    """
    if database not in NOTION_DATABASES:
        raise ValueError(f"Unknown database '{database}'. Use 'applications' or 'tasks'.")
    rows = notion_api.query(database) if LIVE else NOTION_DATABASES[database]
    if status:
        rows = [row for row in rows if row["status"].lower() == status.lower()]
    return rows


def update_application_status(row_id: str, status: str) -> bool:
    """Change one application's status and return whether anything was really saved.

    Live mode writes to Notion and returns True. Mock mode only checks the row exists and
    returns False: the sample data must stay fixed, or one demo visitor's click would change
    the answers for everyone and break the evals' known answers.
    """
    if LIVE:
        notion_api.update_status(row_id, status)
        return True
    if not any(row["id"] == row_id for row in NOTION_DATABASES["applications"]):
        raise ValueError(f"Unknown application '{row_id}'.")
    return False
