import re
from dataclasses import dataclass

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|hello)\s+)?(?:jarvis|buddy)[\s,.:;!?-]+",
    re.IGNORECASE,
)

_NEW_PHRASES = frozenset(
    {
        "new session",
        "start new session",
        "start a new session",
        "new thread",
        "new conversation",
        "start fresh",
        "fresh session",
    }
)
_LIST_PHRASES = frozenset(
    {
        "list sessions",
        "list my sessions",
        "show sessions",
        "show my sessions",
        "recent sessions",
        "what sessions do i have",
    }
)
_CURRENT_PHRASES = frozenset(
    {
        "current session",
        "which session am i in",
        "what session is this",
    }
)

_SWITCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^switch\s+(?:session|thread|conversation)\s+to\s+(.+)$"),
    re.compile(r"^switch\s+to\s+(?:the\s+|my\s+)?(?:session|thread|conversation)\s+(.+)$"),
    re.compile(r"^switch\s+to\s+(?:the\s+|my\s+)?(.+?)\s+(?:session|thread|conversation)$"),
    re.compile(r"^go\s+back\s+to\s+(?:the\s+|my\s+)?(?:session|thread|conversation)\s+(.+)$"),
    re.compile(r"^go\s+back\s+to\s+(?:the\s+|my\s+)?(.+?)\s+(?:session|thread|conversation)$"),
    re.compile(r"^resume\s+(?:the\s+|my\s+)?(?:session|thread|conversation)\s+(.+)$"),
    re.compile(r"^resume\s+(?:the\s+|my\s+)?(.+?)\s+(?:session|thread|conversation)$"),
    re.compile(r"^open\s+(?:the\s+|my\s+)?(?:session|thread|conversation)\s+(.+)$"),
    re.compile(r"^open\s+(?:the\s+|my\s+)?(.+?)\s+(?:session|thread|conversation)$"),
)


@dataclass(frozen=True)
class SessionCommand:
    action: str  # "new" | "list" | "switch" | "current"
    target: str = ""


def parse_session_command(transcript: str) -> SessionCommand | None:
    """Strictly parses explicit voice session/thread commands without hijacking app commands."""
    raw = str(transcript or "").strip()
    if not raw:
        return None

    without_wake = _WAKE_PREFIX_RE.sub("", raw).strip()
    normalized = re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", "", without_wake)).strip().lower()
    if not normalized:
        return None

    if normalized in _NEW_PHRASES:
        return SessionCommand(action="new")
    if normalized in _LIST_PHRASES:
        return SessionCommand(action="list")
    if normalized in _CURRENT_PHRASES:
        return SessionCommand(action="current")
    if normalized in {"previous session", "last session"}:
        return SessionCommand(action="switch", target="previous")

    for pattern in _SWITCH_PATTERNS:
        match = pattern.match(normalized)
        if match:
            target = match.group(1).strip()
            if target:
                return SessionCommand(action="switch", target=target)

    return None
