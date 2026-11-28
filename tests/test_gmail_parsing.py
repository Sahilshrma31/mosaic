"""Tests for turning Gmail API messages into mail text (live mode). No network: the payloads are
built here in the shape the Gmail API returns, with base64url-encoded bodies."""

import base64

import gmail_api


def part(mime_type: str, text: str) -> dict:
    return {"mimeType": mime_type, "body": {"data": base64.urlsafe_b64encode(text.encode()).decode()}}


def multipart(*parts: dict) -> dict:
    return {"mimeType": "multipart/alternative", "body": {}, "parts": list(parts)}


def test_the_plain_text_part_is_preferred():
    payload = multipart(part("text/plain", "Round 1 is on 28 October."), part("text/html", "<p>HTML copy</p>"))
    assert gmail_api._body_text(payload) == "Round 1 is on 28 October."


def test_an_html_only_mail_is_turned_into_text():
    html = ("<html><head><style>p { color: red }</style><script>track()</script></head><body>"
            "<h1>Google on-campus test</h1><p>Register by <b>26 October</b> &amp; bring your ID.</p>"
            "<ul><li>Online</li><li>90 minutes</li></ul></body></html>")
    text = gmail_api._body_text(multipart(part("text/html", html)))
    assert "Register by 26 October & bring your ID." in text
    assert "Online\n90 minutes" in text
    assert "color" not in text and "track" not in text  # no CSS or script leaks into the text


def test_nested_multiparts_are_searched():
    payload = {"mimeType": "multipart/mixed", "parts": [
        multipart(part("text/plain", "Offer: Rs 80,000 a month.")),
        {"mimeType": "application/pdf", "body": {"attachmentId": "x"}},
    ]}
    assert gmail_api._body_text(payload) == "Offer: Rs 80,000 a month."


def test_a_quoted_earlier_mail_is_cut_off():
    """The newest mail must not also carry the old deadline it quotes."""
    reply = ("The deadline is extended to 30 October.\n\n"
             "On Fri, 10 Oct 2026 at 09:30, Dr. Meera Iyer <meera.iyer@college.edu> wrote:\n"
             "> The submission deadline is 25 October.")
    text = gmail_api._body_text(part("text/plain", reply))
    assert text == "The deadline is extended to 30 October."


def test_outlook_and_angle_bracket_quotes_are_cut_too():
    outlook = "Confirmed for Monday.\n-----Original Message-----\nFrom: HR\nOld schedule: Friday."
    angle = "Thanks, see you then.\n> Can you do Friday?"
    assert gmail_api._body_text(part("text/plain", outlook)) == "Confirmed for Monday."
    assert gmail_api._body_text(part("text/plain", angle)) == "Thanks, see you then."


def test_a_mail_that_is_only_a_quote_is_kept():
    text = gmail_api._body_text(part("text/plain", "> Forwarded note: lab moved to Room 4."))
    assert "Room 4" in text


def test_long_mails_are_capped():
    text = gmail_api._body_text(part("text/plain", "word " * 5000))
    assert len(text) <= gmail_api.MAX_BODY_CHARS + len(" [mail truncated]")
    assert text.endswith("[mail truncated]")


def test_a_mail_with_no_text_falls_back_to_the_snippet():
    message = {"id": "m1", "threadId": "t1", "snippet": "Short preview", "labelIds": ["INBOX"],
               "internalDate": "1792900000000",
               "payload": {"mimeType": "image/png", "headers": [{"name": "Subject", "value": "Photo"}], "body": {}}}
    flat = gmail_api._flatten(message)
    assert flat["body"] == "Short preview" and flat["subject"] == "Photo"
    assert flat["date"].startswith("2026-")  # no Date header: Gmail's receive time is used
