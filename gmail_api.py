"""Live Gmail search: fetch candidate mails from the Gmail API and rank them like the mock does.

Gmail's own search ANDs the keywords ("DBMS OS ML project" only matches mails containing all
four words), which made multi-word queries return nothing. So we search Gmail once per word,
flatten every candidate into the same dict the mock data uses, and let tools.rank() pick the
best ones with the exact scoring the mock search uses.
"""

import base64
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import quote

from gmail_auth import get_gmail_service
from tools import rank, search_words

# Candidates fetched per query word before ranking. Gmail returns matches newest first, not by
# relevance. One shared OR query of 15 let common words ("intern", "application") fill every
# slot with recent mails, so an older Swiggy rejection never even reached the ranking; a few
# candidates per word guarantee every word brings its own mails.
PER_WORD = 4
# Cap on candidates in total. Gmail advises at most 50 calls per batch request.
MAX_CANDIDATES = 40

_service = None
_account = None  # the logged-in address, e.g. mosaic.test.sahil@gmail.com


def _gmail():
    """Build the Gmail client once per process and reuse it. It refreshes its own access token."""
    global _service, _account
    if _service is None:
        _service = get_gmail_service(interactive=False)
        _account = _service.users().getProfile(userId="me").execute()["emailAddress"]
    return _service


def _web_url(thread_id: str) -> str:
    """Link that opens this mail in Gmail on the right account.

    "/mail/u/0/" means "the first account signed in to this browser", which is usually the
    user's main Gmail, not the test account. `authuser=<address>` makes Gmail switch to the
    account the mail actually belongs to. The web UI opens conversations by thread id.
    """
    return f"https://mail.google.com/mail/?authuser={quote(_account or '', safe='@')}#all/{thread_id}"


# Long mails (newsletters, long threads) are cut here: everything sent to the model costs tokens
# on every later round of the question, and the facts that matter are near the top.
MAX_BODY_CHARS = 4000

# Where a reply starts quoting the mail it answers. Gmail and Apple Mail write "On <date>, <name>
# wrote:", Outlook a "-----Original Message-----" line, and plain-text clients prefix quoted
# lines with ">".
_QUOTE_START = re.compile(r"^(On .{1,200}wrote:\s*$|-{2,}\s*Original Message\s*-{2,}|>)", re.MULTILINE)


class _HTMLText(HTMLParser):
    """Collects the readable text of an HTML mail, one line per block, without scripts or styles."""

    BLOCKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote"}

    def __init__(self) -> None:
        super().__init__()  # convert_charrefs=True: "&amp;" and "&#8377;" arrive as text
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def _html_to_text(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    return "".join(parser.parts)


def _find_part(payload: dict, mime_type: str) -> str | None:
    """The decoded text of the first part with this MIME type, searching nested multiparts."""
    if payload.get("mimeType") == mime_type and payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")
    for part in payload.get("parts", []):
        found = _find_part(part, mime_type)
        if found is not None:
            return found
    return None


def _clean(text: str) -> str:
    """Drop the quoted earlier mail, squeeze blank lines, and cap the length.

    The quote matters for correctness, not just size: a reply that extends a deadline quotes
    the mail with the old date, and the model would see both dates in the newest mail.
    """
    quote = _QUOTE_START.search(text)
    if quote and text[: quote.start()].strip():  # keep it if the whole mail is a quote
        text = text[: quote.start()]
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(text) > MAX_BODY_CHARS:
        text = text[:MAX_BODY_CHARS].rstrip() + " [mail truncated]"
    return text


def _body_text(payload: dict) -> str:
    """The readable text of a message: its text/plain part, or else its HTML turned into text.

    Gmail returns the body base64url-encoded, and multipart mails nest it inside `parts`
    (possibly several levels deep). Many real mails (portals, recruiting platforms) have no
    plain-text part at all; without the HTML fallback their body was only Gmail's short snippet.
    """
    plain = _find_part(payload, "text/plain")
    if plain and plain.strip():
        return _clean(plain)
    html = _find_part(payload, "text/html")
    return _clean(_html_to_text(html)) if html else ""


def _flatten(message: dict) -> dict:
    """Turn one Gmail API message into the flat dict shape of mock_data/emails.json."""
    headers = {h["name"].lower(): h["value"] for h in message["payload"].get("headers", [])}
    try:
        date = parsedate_to_datetime(headers["date"]).isoformat()
    except (KeyError, TypeError, ValueError):
        # No usable Date header: fall back to when Gmail received the mail (ms since epoch).
        date = datetime.fromtimestamp(int(message["internalDate"]) / 1000, tz=UTC).isoformat()
    return {
        "id": message["id"],
        "thread_id": message["threadId"],
        "from": headers.get("from", ""),
        "to": headers.get("to", ""),
        "subject": headers.get("subject", ""),
        "date": date,
        "labels": message.get("labelIds", []),
        "body": _body_text(message["payload"]) or message.get("snippet", ""),
        "url": _web_url(message["threadId"]),
    }


def _run_batch(gmail, requests: list) -> list[dict]:
    """Send many Gmail API calls in ONE HTTP round trip (a batch request), replies in order.

    Calling messages.get once per id took ~0.8s each on a slow network (7s for 8 mails).
    A batch packs all the calls into a single request and Google returns every reply together.
    A call that fails on its own (e.g. a mail deleted in the meantime) is skipped, but if every
    one fails, the first error is raised.
    """
    replies: dict[str, dict] = {}
    errors = []

    def collect(request_id, response, exception):
        if exception is None:
            replies[request_id] = response
        else:
            errors.append(exception)

    batch = gmail.new_batch_http_request(callback=collect)
    for i, request in enumerate(requests):
        batch.add(request, request_id=str(i))
    batch.execute()

    if errors and not replies:
        raise errors[0]
    return [replies[str(i)] for i in range(len(requests)) if str(i) in replies]


def _candidate_ids(gmail, query_words: list[str]) -> list[str]:
    """Search Gmail once per word (all in one batch) and merge the ids, taking turns per word.

    Taking turns (first hit of every word, then second hit of every word, ...) means that if
    MAX_CANDIDATES cuts the list, every word has still contributed its best candidates.
    """
    lists = _run_batch(
        gmail, [gmail.users().messages().list(userId="me", q=word, maxResults=PER_WORD) for word in query_words]
    )
    per_word = [[ref["id"] for ref in found.get("messages", [])] for found in lists]
    ids: list[str] = []
    for turn in range(PER_WORD):
        for word_ids in per_word:
            if turn < len(word_ids) and word_ids[turn] not in ids:
                ids.append(word_ids[turn])
    return ids[:MAX_CANDIDATES]


def search(query: str, max_results: int = 5) -> list[dict]:
    """Return the best-matching mails from the real inbox, ranked by tools.rank().

    Two round trips in total: one batch of per-word searches for candidate ids, then one
    batch that fetches all those messages.
    """
    # The student's words plus related ones ("rejection" also fetches mails saying "regret"):
    # Gmail matches whole words only, so a mail can't be ranked unless some word fetched it.
    query_words = search_words(query)
    if not query_words:
        return []

    gmail = _gmail()
    message_ids = _candidate_ids(gmail, query_words)
    if not message_ids:
        return []
    messages = _run_batch(
        gmail, [gmail.users().messages().get(userId="me", id=message_id, format="full") for message_id in message_ids]
    )
    return rank(query, [_flatten(message) for message in messages], max_results)
