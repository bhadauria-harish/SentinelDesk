import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sentineldesk import config
from sentineldesk.history.db import REDACTED_KEYS

SCHEMA_VERSION = 1

_CASSETTE_REDACTED_KEYS = frozenset(
    {
        *REDACTED_KEYS,
        "cookie",
        "cookies",
        "credential",
        "credentials",
        "api-key",
        "x-api-key",
        "access_token",
        "refresh_token",
        "client_secret",
    }
)

_SENSITIVE_KEY_SUFFIXES = (
    "_api_key",
    "_token",
    "_secret",
    "_password",
    "_credential",
    "_credentials",
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgsk_[A-Za-z0-9_-]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+\S+"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\bya29\.[A-Za-z0-9._-]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_TOKEN]"),
)

_UNTRUSTED_TAGS = (
    "untrusted_email_content",
    "untrusted_web_content",
    "untrusted_code_content",
    "untrusted_mcp_content",
)


def _is_sensitive_key(key: Any) -> bool:
    lower = str(key).strip().lower()
    return lower in _CASSETTE_REDACTED_KEYS or lower.endswith(_SENSITIVE_KEY_SUFFIXES)


def _scrub_secret_text(text: str) -> str:
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def truncate_output(text: str, max_chars: int | None = None) -> str:
    """Truncates text to `max_chars` while keeping any opened untrusted tags balanced."""
    limit = int(
        max_chars
        if max_chars is not None
        else getattr(config, "CASSETTE_MAX_OUTPUT_CHARS", 4000)
    )
    raw = str(text or "")
    if len(raw) <= limit:
        return raw

    missing_closes = [
        f"</{tag}>"
        for tag in _UNTRUSTED_TAGS
        if f"<{tag}>" in raw and f"</{tag}>" not in raw[:limit]
    ]
    suffix = "\n[...truncated]" + (
        "\n" + "\n".join(missing_closes) if missing_closes else ""
    )
    head_budget = max(0, limit - len(suffix))
    truncated = raw[:head_budget].rstrip()

    # Re-check tags on the final sliced head so a tag split at head_budget stays closed.
    final_closes = [
        f"</{tag}>"
        for tag in _UNTRUSTED_TAGS
        if f"<{tag}>" in truncated and f"</{tag}>" not in truncated
    ]
    final_suffix = "\n[...truncated]" + (
        "\n" + "\n".join(final_closes) if final_closes else ""
    )
    if len(final_suffix) > len(suffix):
        head_budget = max(0, limit - len(final_suffix))
        truncated = raw[:head_budget].rstrip()
    return truncated + final_suffix


def sanitize_cassette_data(
    value: Any,
    *,
    max_text_chars: int | None = None,
) -> Any:
    """Recursively redacts sensitive keys and secret-shaped tokens in cassette records."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if _is_sensitive_key(k):
                sanitized[str(k)] = "[REDACTED]"
            else:
                sanitized[str(k)] = sanitize_cassette_data(v, max_text_chars=max_text_chars)
        return sanitized
    if isinstance(value, list):
        return [sanitize_cassette_data(item, max_text_chars=max_text_chars) for item in value]
    if isinstance(value, tuple):
        return [sanitize_cassette_data(item, max_text_chars=max_text_chars) for item in value]
    if isinstance(value, str):
        scrubbed = _scrub_secret_text(value)
        if max_text_chars is not None:
            return truncate_output(scrubbed, max_chars=max_text_chars)
        return scrubbed
    return value


def build_turn_record(
    *,
    session_id: str,
    turn_index: int,
    router_model: str,
    transcript: str,
    had_pending_interrupt: bool = False,
    llm_turns: list[dict[str, Any]] | None = None,
    policy_decisions: list[dict[str, Any]] | None = None,
    interrupts: list[dict[str, Any]] | None = None,
    tool_results: list[dict[str, Any]] | None = None,
    final_response: str = "",
    emergency_stopped: bool = False,
    error: str | None = None,
    timings: dict[str, Any] | None = None,
    cassette_id: str | None = None,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Builds a schema-v1 turn cassette dictionary ready for sanitization and storage."""
    max_out = int(getattr(config, "CASSETTE_MAX_OUTPUT_CHARS", 4000))
    safe_results = []
    for item in tool_results or []:
        safe_results.append(
            {
                "tool_call_id": str(item.get("tool_call_id", "")),
                "tool_name": str(item.get("tool_name", "")),
                "status": str(item.get("status", "")),
                "output": truncate_output(
                    _scrub_secret_text(str(item.get("output", ""))),
                    max_chars=max_out,
                ),
            }
        )

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cassette_id": cassette_id or f"turn-{uuid.uuid4().hex[:12]}",
        "session_id": session_id,
        "turn_index": int(turn_index),
        "timestamp_utc": timestamp_utc or datetime.now(UTC).isoformat(),
        "router_model": str(router_model),
        "transcript": _scrub_secret_text(str(transcript)),
        "had_pending_interrupt": bool(had_pending_interrupt),
        "llm_turns": sanitize_cassette_data(list(llm_turns or [])),
        "policy_decisions": sanitize_cassette_data(list(policy_decisions or [])),
        "interrupts": sanitize_cassette_data(list(interrupts or [])),
        "tool_results": safe_results,
        "final_response": truncate_output(
            _scrub_secret_text(str(final_response)),
            max_chars=max_out,
        ),
        "emergency_stopped": bool(emergency_stopped),
        "error": sanitize_cassette_data(error),
        "timings": sanitize_cassette_data(dict(timings)) if timings is not None else None,
    }
    return record


class CassetteRecorder:
    """Appends sanitized JSONL turn cassettes to `<cassettes_dir>/<session_id>.jsonl`."""

    def __init__(
        self,
        cassettes_dir: Path | None = None,
        session_id: str | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.cassettes_dir = Path(cassettes_dir) if cassettes_dir is not None else None
        self.session_id = session_id or datetime.now(UTC).strftime("session_%Y%m%d_%H%M%S_%f")
        self._enabled_override = enabled

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return bool(getattr(config, "RECORD_CASSETTES", True))

    @property
    def cassette_path(self) -> Path:
        base = self.cassettes_dir if self.cassettes_dir is not None else config.CASSETTES_DIR
        return base / f"{self.session_id}.jsonl"

    def append_turn(self, record: dict[str, Any]) -> Path | None:
        """Sanitizes and appends a single turn record. Returns None when recording is disabled."""
        if not self.enabled:
            return None

        target = self.cassette_path
        target.parent.mkdir(parents=True, exist_ok=True)

        max_out = int(getattr(config, "CASSETTE_MAX_OUTPUT_CHARS", 4000))
        sanitized = sanitize_cassette_data(record)
        sanitized.setdefault("schema_version", SCHEMA_VERSION)
        sanitized.setdefault("session_id", self.session_id)

        for item in sanitized.get("tool_results") or []:
            if isinstance(item, dict) and "output" in item:
                item["output"] = truncate_output(str(item["output"]), max_chars=max_out)
        if "final_response" in sanitized and isinstance(sanitized["final_response"], str):
            sanitized["final_response"] = truncate_output(
                sanitized["final_response"], max_chars=max_out
            )

        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sanitized, ensure_ascii=False) + "\n")
        return target


def load_cassettes(path: Path) -> list[dict[str, Any]]:
    """Loads turn cassette records from a `.jsonl` file or directory of `.jsonl` files."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Cassette path not found: {target}")

    files = sorted(target.glob("*.jsonl")) if target.is_dir() else [target]
    records: list[dict[str, Any]] = []
    for file_path in files:
        for line_no, raw_line in enumerate(
            file_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in cassette {file_path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise TypeError(
                    f"Expected JSON object in cassette {file_path}:{line_no}."
                )
            records.append(parsed)
    return records
