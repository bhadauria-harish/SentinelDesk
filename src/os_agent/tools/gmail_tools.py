import base64
import html
import os
import re
import socket
from email.message import EmailMessage
from email.utils import getaddresses
from pathlib import Path
from typing import Any

import httplib2
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_httplib2 import AuthorizedHttp
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langchain_core.tools import tool

from os_agent import config

# Least privilege: read inbox + create drafts / send mail (no delete or full modify)
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
]

_GMAIL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_EMAIL_RE = re.compile(r"^[^@\s<>,;]+@[^@\s<>,;]+\.[^@\s<>,;]+$")
_CLOSING_TAG_RE = re.compile(r"</\s*untrusted_email_content\s*>", re.IGNORECASE)
_OPENING_TAG_RE = re.compile(r"<\s*untrusted_email_content\s*>", re.IGNORECASE)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_BLOCK_TAG_RE = re.compile(r"<(br|/p|/div|/li|/tr|/h[1-6])\b[^>]*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"<[^>]+>")


def _save_token_atomic(token_path: Path, creds: Credentials) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = token_path.with_suffix(".json.tmp")
    tmp_path.write_text(creds.to_json(), encoding="utf-8")
    os.replace(tmp_path, token_path)


def _load_credentials() -> Credentials:
    creds_path = Path(config.GMAIL_CREDENTIALS_FILE)
    token_path = Path(config.GMAIL_TOKEN_FILE)

    if not token_path.exists():
        raise FileNotFoundError(
            f"Gmail token not found at {token_path}. "
            "Run: uv run python -m os_agent.tools.gmail_tools"
        )

    creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        _save_token_atomic(token_path, creds)

    if not creds.valid:
        if not creds_path.exists():
            raise FileNotFoundError(f"Gmail credentials file not found at {creds_path}.")
        raise RefreshError(
            "Gmail authorization is invalid or expired. "
            "Re-run: uv run python -m os_agent.tools.gmail_tools"
        )

    return creds


def authenticate_interactive() -> Path:
    """One-time browser OAuth flow run manually from CLI (never from a voice turn)."""
    creds_path = Path(config.GMAIL_CREDENTIALS_FILE)
    token_path = Path(config.GMAIL_TOKEN_FILE)
    if not creds_path.exists():
        raise FileNotFoundError(f"Missing OAuth client file: {creds_path}")

    flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), SCOPES)
    creds = flow.run_local_server(port=0)
    _save_token_atomic(token_path, creds)
    return token_path


def _get_gmail_service():
    creds = _load_credentials()
    http = httplib2.Http(timeout=float(config.GMAIL_TIMEOUT_S))
    authed_http = AuthorizedHttp(creds, http=http)
    return build("gmail", "v1", http=authed_http, cache_discovery=False)


def _wrap_untrusted(text: str) -> str:
    cleaned = _CLOSING_TAG_RE.sub("[removed_close_tag]", text)
    cleaned = _OPENING_TAG_RE.sub("[removed_open_tag]", cleaned)
    return f"<untrusted_email_content>\n{cleaned}\n</untrusted_email_content>"


def _header_value(headers: list[dict[str, str]], name: str) -> str:
    target = name.lower()
    for h in headers:
        if str(h.get("name", "")).lower() == target:
            return str(h.get("value", "")).strip()
    return ""


def _decode_b64url(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")


def _strip_html(raw_html: str) -> str:
    text = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    text = _BLOCK_TAG_RE.sub("\n", text)
    text = _ANY_TAG_RE.sub("", text)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _collect_body_parts(
    payload: dict[str, Any],
    plain_parts: list[str],
    html_parts: list[str],
) -> None:
    if payload.get("filename"):
        return  # Skip attachments

    mime = str(payload.get("mimeType", "")).lower()
    data = (payload.get("body") or {}).get("data")
    if data:
        decoded = _decode_b64url(data)
        if mime == "text/plain":
            plain_parts.append(decoded)
        elif mime == "text/html":
            html_parts.append(decoded)

    for part in payload.get("parts") or []:
        _collect_body_parts(part, plain_parts, html_parts)


def _extract_body_text(payload: dict[str, Any]) -> str:
    plain_parts: list[str] = []
    html_parts: list[str] = []
    _collect_body_parts(payload, plain_parts, html_parts)

    if plain_parts:
        text = "\n".join(p.strip() for p in plain_parts if p.strip())
    elif html_parts:
        text = _strip_html("\n".join(html_parts))
    else:
        text = ""

    max_chars = int(config.GMAIL_MAX_BODY_CHARS)
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "\n[...truncated]"
    return text


def _validate_recipient(recipient: str) -> str:
    cleaned = recipient.strip()
    if "\r" in cleaned or "\n" in cleaned:
        raise ValueError("Recipient cannot contain newline characters.")
    if not _EMAIL_RE.match(cleaned):
        raise ValueError(f"Invalid recipient email address: '{cleaned}'.")
    return cleaned


def _sanitize_subject(subject: str) -> str:
    cleaned = subject.strip()
    if "\r" in cleaned or "\n" in cleaned:
        raise ValueError("Subject cannot contain newline characters.")
    return cleaned


def _build_raw_message(recipient: str, subject: str, body: str) -> str:
    msg = EmailMessage()
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


def _extract_addresses(header_val: str) -> set[str]:
    return {addr.strip().lower() for _name, addr in getaddresses([header_val]) if addr.strip()}


def _is_http_timeout(exc: HttpError) -> bool:
    status = getattr(getattr(exc, "resp", None), "status", None)
    return status == 504


def _auth_error_message(exc: Exception) -> str:
    return f"Gmail is not authorized: {exc}"


@tool
def check_unread_emails(max_results: int = 5) -> str:
    """List unread inbox emails with sender, subject, date, snippet, and message_id."""
    limit = max(1, min(int(max_results), int(config.GMAIL_MAX_UNREAD)))
    try:
        service = _get_gmail_service()
        resp = (
            service.users()
            .messages()
            .list(userId="me", q="is:unread in:inbox", maxResults=limit)
            .execute(num_retries=0)
        )
        items = resp.get("messages") or []
        if not items:
            return "You have no unread emails in your inbox."

        lines: list[str] = [f"Found {len(items)} unread email(s):"]
        for item in items:
            msg_id = str(item.get("id", ""))
            if not _GMAIL_ID_RE.match(msg_id):
                continue
            try:
                msg = (
                    service.users()
                    .messages()
                    .get(
                        userId="me",
                        id=msg_id,
                        format="metadata",
                        metadataHeaders=["From", "Subject", "Date"],
                    )
                    .execute(num_retries=0)
                )
            except HttpError:
                continue

            headers = (msg.get("payload") or {}).get("headers") or []
            sender = _header_value(headers, "From") or "Unknown sender"
            subject = _header_value(headers, "Subject") or "(no subject)"
            date = _header_value(headers, "Date")
            snippet = html.unescape(str(msg.get("snippet", "")).strip())
            lines.append(
                f"- id={msg_id} | From: {sender} | Subject: {subject} | Date: {date} | Snippet: {snippet}"
            )

        return _wrap_untrusted("\n".join(lines))
    except (FileNotFoundError, RefreshError) as exc:
        return _auth_error_message(exc)
    except (TimeoutError, socket.timeout):
        raise
    except HttpError as exc:
        if _is_http_timeout(exc):
            raise TimeoutError(f"Gmail list timed out (HTTP 504): {exc}") from exc
        return f"Gmail API error while checking unread emails: HTTP {getattr(exc.resp, 'status', '?')}."


@tool
def read_email(message_id: str) -> str:
    """Read the full text (truncated safely) of one Gmail message using its message_id."""
    msg_id = message_id.strip()
    if not _GMAIL_ID_RE.match(msg_id):
        return f"Invalid Gmail message_id: '{msg_id}'."

    try:
        service = _get_gmail_service()
        msg = (
            service.users()
            .messages()
            .get(userId="me", id=msg_id, format="full")
            .execute(num_retries=0)
        )
        payload = msg.get("payload") or {}
        headers = payload.get("headers") or []
        sender = _header_value(headers, "From") or "Unknown sender"
        to_addr = _header_value(headers, "To")
        subject = _header_value(headers, "Subject") or "(no subject)"
        date = _header_value(headers, "Date")
        body_text = _extract_body_text(payload) or html.unescape(str(msg.get("snippet", "")).strip())

        rendered = (
            f"id={msg_id}\n"
            f"From: {sender}\n"
            f"To: {to_addr}\n"
            f"Date: {date}\n"
            f"Subject: {subject}\n\n"
            f"{body_text or '(empty body)'}"
        )
        return _wrap_untrusted(rendered)
    except (FileNotFoundError, RefreshError) as exc:
        return _auth_error_message(exc)
    except (TimeoutError, socket.timeout):
        raise
    except HttpError as exc:
        if _is_http_timeout(exc):
            raise TimeoutError(f"Gmail read timed out (HTTP 504): {exc}") from exc
        return f"Gmail API error while reading email '{msg_id}': HTTP {getattr(exc.resp, 'status', '?')}."


@tool
def draft_email(recipient: str, subject: str, body: str) -> str:
    """Save an email draft in Gmail without sending it. Returns the draft_id for review/sending."""
    try:
        clean_to = _validate_recipient(recipient)
        clean_subject = _sanitize_subject(subject)
    except ValueError as exc:
        return f"Cannot create draft: {exc}"

    try:
        service = _get_gmail_service()
        raw = _build_raw_message(clean_to, clean_subject, body)
        created = (
            service.users()
            .drafts()
            .create(userId="me", body={"message": {"raw": raw}})
            .execute(num_retries=0)
        )
        draft_id = str(created.get("id", ""))
        return (
            f"Draft saved (draft_id={draft_id}) to {clean_to} with subject '{clean_subject}'. "
            "It has not been sent yet."
        )
    except (FileNotFoundError, RefreshError) as exc:
        return _auth_error_message(exc)
    except (TimeoutError, socket.timeout):
        raise
    except HttpError as exc:
        if _is_http_timeout(exc):
            raise TimeoutError(f"Gmail draft timed out (HTTP 504): {exc}") from exc
        return f"Gmail API error while saving draft: HTTP {getattr(exc.resp, 'status', '?')}."


@tool
def send_email(recipient: str, subject: str, body: str = "", draft_id: str = "") -> str:
    """Send an email via Gmail (requires user confirmation). If draft_id is given, sends that exact saved draft after verifying recipient and subject match."""
    try:
        clean_to = _validate_recipient(recipient)
        clean_subject = _sanitize_subject(subject)
    except ValueError as exc:
        return f"Cannot send email: {exc}"

    clean_draft_id = draft_id.strip()
    if clean_draft_id and not _GMAIL_ID_RE.match(clean_draft_id):
        return f"Invalid Gmail draft_id: '{clean_draft_id}'."
    if not clean_draft_id and not body.strip():
        return "Cannot send email: provide either a non-empty body or a valid draft_id."

    if getattr(config, "GMAIL_DRY_RUN", False):
        target = (
            f"draft '{clean_draft_id}' to {clean_to}"
            if clean_draft_id
            else f"email to {clean_to}"
        )
        print(f"[dry-run] Skipped real Gmail send: {target} | Subject: '{clean_subject}'")
        return f"[DRY RUN] Would have sent {target} with subject '{clean_subject}'."

    try:
        service = _get_gmail_service()

        if clean_draft_id:
            draft = (
                service.users()
                .drafts()
                .get(userId="me", id=clean_draft_id, format="metadata")
                .execute(num_retries=0)
            )
            headers = ((draft.get("message") or {}).get("payload") or {}).get("headers") or []
            draft_addrs = _extract_addresses(_header_value(headers, "To"))
            draft_subject = _header_value(headers, "Subject")

            if draft_addrs != {clean_to.lower()} or draft_subject != clean_subject:
                return (
                    "Refused to send: saved draft headers do not match the approved recipient "
                    f"({clean_to}) and subject ('{clean_subject}')."
                )

            service.users().drafts().send(
                userId="me",
                body={"id": clean_draft_id},
            ).execute(num_retries=0)
            return f"Draft '{clean_draft_id}' sent to {clean_to} with subject '{clean_subject}'."

        raw = _build_raw_message(clean_to, clean_subject, body)
        service.users().messages().send(
            userId="me",
            body={"raw": raw},
        ).execute(num_retries=0)
        return f"Email sent to {clean_to} with subject '{clean_subject}'."
    except (FileNotFoundError, RefreshError) as exc:
        return _auth_error_message(exc)
    except (TimeoutError, socket.timeout):
        # Let graph.py record UNKNOWN so an email is never blindly double-sent
        raise
    except HttpError as exc:
        if _is_http_timeout(exc):
            raise TimeoutError(f"Gmail send timed out (HTTP 504): {exc}") from exc
        return f"Gmail API error while sending email: HTTP {getattr(exc.resp, 'status', '?')}."


GMAIL_TOOLS = [check_unread_emails, read_email, draft_email, send_email]


if __name__ == "__main__":
    saved = authenticate_interactive()
    print(f"Gmail OAuth token saved -> {saved}")