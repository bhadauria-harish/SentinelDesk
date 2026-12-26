import re
from urllib.parse import urlparse

from sentineldesk import config
from sentineldesk.voice.audio_io import _is_protected_period

_UNTRUSTED_TAG_RE = re.compile(r"</?\s*untrusted_[a-z0-9_]*content\b[^>]*>", re.IGNORECASE)
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)", re.IGNORECASE)
_PAREN_URL_RE = re.compile(r"\s*\(\s*(?:https?://|www\.)[^)\s]+\s*\)", re.IGNORECASE)
_RAW_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()\"'\]]+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\\\s\"'<>|:*?,;]+\\)+([^\\\s\"'<>|:*?,;]+)")
_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/])(?:/[A-Za-z0-9._-]+){2,}")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?(?:\s*\|\s*:?-{2,}:?)+\s*\|?\s*$", re.MULTILINE)
_HRULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+|>\s*)", re.MULTILINE)
_BOLD_ITALIC_RE = re.compile(r"\*{1,3}([^*]+)\*{1,3}")
_UNDERSCORE_EMPH_RE = re.compile(r"(?<!\w)_{1,2}([^_\n]+)_{1,2}(?!\w)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

_CODE_ONLY_FALLBACK = "I've printed the code snippet on screen."
_TRUNCATED_CUE = "Full details are on screen."


def _url_to_host(raw_url: str) -> str:
    """Extracts a clean spoken hostname (e.g., 'github.com') while keeping trailing punctuation."""
    trailing = ""
    url = raw_url
    while url and url[-1] in ".,;:!?":
        trailing = url[-1] + trailing
        url = url[:-1]
    parse_target = f"https://{url}" if url.lower().startswith("www.") else url
    host = (urlparse(parse_target).hostname or "").strip().lower().removeprefix("www.")
    return f"{host}{trailing}" if host else trailing


def _split_display_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    buf: list[str] = []
    length = len(text)
    for idx, ch in enumerate(text):
        buf.append(ch)
        if ch in ".?!":
            if ch == "." and _is_protected_period(text, idx):
                continue
            next_ch = text[idx + 1] if idx + 1 < length else ""
            if next_ch and not next_ch.isspace() and next_ch not in "\"')]":
                continue
            piece = "".join(buf).strip()
            if piece:
                sentences.append(piece)
            buf.clear()
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)
    return sentences


def _trim_at_word(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    window = text[:limit].rstrip()
    space = window.rfind(" ")
    if space > limit // 2:
        window = window[:space]
    return window.rstrip(" ,;:-")


def format_for_speech(
    text: str,
    *,
    max_sentences: int | None = None,
    max_chars: int | None = None,
    is_confirmation: bool = False,
) -> str:
    """Converts raw display text into concise, natural spoken text without mutating display logs."""
    raw = str(text or "")
    if not raw.strip():
        return ""

    cleaned = _UNTRUSTED_TAG_RE.sub(" ", raw)

    had_code_block = bool(_FENCED_CODE_RE.search(cleaned))
    cleaned = _FENCED_CODE_RE.sub(" ", cleaned)

    # Markdown links keep label only; parenthesized raw URLs drop entirely
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _PAREN_URL_RE.sub("", cleaned)
    cleaned = _RAW_URL_RE.sub(lambda m: _url_to_host(m.group(0)), cleaned)

    # Simplify deep filesystem paths to just their basename
    cleaned = _WIN_PATH_RE.sub(r"\1", cleaned)
    cleaned = _POSIX_PATH_RE.sub(lambda m: m.group(0).rsplit("/", 1)[-1], cleaned)

    # Strip markdown tables, horizontal rules, headings, lists, and inline emphasis
    cleaned = _TABLE_SEP_RE.sub(" ", cleaned)
    cleaned = _HRULE_RE.sub(" ", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = _UNDERSCORE_EMPH_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("`", "").replace("|", " ")

    # Normalize whitespace across lines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    lines = [line for line in lines if line]
    normalized = " ".join(lines)
    normalized = re.sub(r"\s+([.,;:!?])", r"\1", normalized)
    normalized = re.sub(r"[ \t]{2,}", " ", normalized).strip()

    if not normalized:
        return _CODE_ONLY_FALLBACK if had_code_block else ""

    if is_confirmation:
        return normalized

    sent_limit = int(
        max_sentences if max_sentences is not None else getattr(config, "SPEECH_MAX_SENTENCES", 3)
    )
    char_limit = int(
        max_chars if max_chars is not None else getattr(config, "SPEECH_MAX_CHARS", 420)
    )

    sentences = _split_display_sentences(normalized)
    truncated = False

    if sent_limit > 0 and len(sentences) > sent_limit:
        sentences = sentences[:sent_limit]
        truncated = True

    candidate = " ".join(sentences).strip()
    if char_limit > 0 and len(candidate) > char_limit:
        truncated = True
        budget = max(1, char_limit - len(_TRUNCATED_CUE) - 1)
        fitted: list[str] = []
        for s in sentences:
            tentative = f"{' '.join(fitted)} {s}".strip() if fitted else s
            if len(tentative) <= budget:
                fitted.append(s)
            else:
                break
        if fitted:
            candidate = " ".join(fitted).strip()
        else:
            candidate = _trim_at_word(candidate, budget)

    if truncated and _TRUNCATED_CUE.lower() not in candidate.lower():
        if candidate and candidate[-1] not in ".?!":
            candidate += "."
        candidate = f"{candidate} {_TRUNCATED_CUE}".strip()

    return candidate
