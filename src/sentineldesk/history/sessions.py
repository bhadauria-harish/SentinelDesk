import re
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rapidfuzz import fuzz

from sentineldesk import config
from sentineldesk.replay.cassette import _scrub_secret_text

_DEFAULT_TITLE = "New session"
_ORDINAL_WORDS: dict[str, int] = {
    "1": 1,
    "one": 1,
    "first": 1,
    "1st": 1,
    "2": 2,
    "two": 2,
    "second": 2,
    "2nd": 2,
    "3": 3,
    "three": 3,
    "third": 3,
    "3rd": 3,
    "4": 4,
    "four": 4,
    "fourth": 4,
    "4th": 4,
    "5": 5,
    "five": 5,
    "fifth": 5,
    "5th": 5,
}
_SWITCH_FUZZY_MIN_SCORE = 68.0
_SWITCH_FUZZY_MIN_MARGIN = 10.0


@dataclass(frozen=True)
class SessionRecord:
    thread_id: str
    title: str
    created_at: str
    last_active_at: str
    turn_count: int
    last_domain: str = ""
    archived: bool = False


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _format_iso(dt: datetime) -> str:
    return _utc_now(dt).isoformat()


def _parse_iso(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _sanitize_title(text: str, max_chars: int | None = None) -> str:
    """Redacts secret/token patterns, collapses whitespace, and trims cleanly at word boundary."""
    limit = int(
        max_chars
        if max_chars is not None
        else getattr(config, "SESSION_TITLE_MAX_CHARS", 60)
    )
    scrubbed = _scrub_secret_text(str(text or ""))
    collapsed = re.sub(r"\s+", " ", scrubbed).strip()
    if not collapsed:
        return _DEFAULT_TITLE
    if len(collapsed) <= limit:
        return collapsed
    window = collapsed[:limit].rstrip()
    space = window.rfind(" ")
    if space > limit // 2:
        window = window[:space]
    return window.rstrip(" ,;:-") or collapsed[:limit]


def _row_to_record(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        thread_id=str(row["thread_id"]),
        title=str(row["title"]),
        created_at=str(row["created_at"]),
        last_active_at=str(row["last_active_at"]),
        turn_count=int(row["turn_count"]),
        last_domain=str(row["last_domain"] or ""),
        archived=bool(row["archived"]),
    )


class SessionManager:
    """Thread-safe SQLite store tracking isolated LangGraph thread_ids and metadata."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        idle_timeout_minutes: int | None = None,
        new_on_startup: bool | None = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.HISTORY_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.idle_timeout_minutes = int(
            idle_timeout_minutes
            if idle_timeout_minutes is not None
            else getattr(config, "SESSION_IDLE_TIMEOUT_MINUTES", 15)
        )
        self.new_on_startup = bool(
            new_on_startup
            if new_on_startup is not None
            else getattr(config, "SESSION_NEW_ON_STARTUP", True)
        )
        self._lock = threading.RLock()
        self._active_thread_id: str | None = None
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        with self._lock, closing(self._connect()) as conn, conn:
            yield conn

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_active_at TEXT NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    last_domain TEXT NOT NULL DEFAULT '',
                    archived INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sessions_active
                ON sessions (archived, last_active_at DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    def _set_active_id(self, conn: sqlite3.Connection, thread_id: str) -> None:
        self._active_thread_id = thread_id
        conn.execute(
            "INSERT INTO session_meta (key, value) VALUES ('active_thread_id', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (thread_id,),
        )

    def _get_persisted_active_id(self, conn: sqlite3.Connection) -> str | None:
        if self._active_thread_id is not None:
            return self._active_thread_id
        row = conn.execute(
            "SELECT value FROM session_meta WHERE key = 'active_thread_id'"
        ).fetchone()
        return str(row["value"]) if row else None

    def create_session(
        self,
        title: str | None = None,
        *,
        thread_id: str | None = None,
        now: datetime | None = None,
    ) -> SessionRecord:
        ts = _format_iso(_utc_now(now))
        clean_title = _sanitize_title(title) if title else _DEFAULT_TITLE
        tid = thread_id or f"sess_{_utc_now(now).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    thread_id, title, created_at, last_active_at, turn_count, last_domain, archived
                ) VALUES (?, ?, ?, ?, 0, '', 0)
                """,
                (tid, clean_title, ts, ts),
            )
            self._set_active_id(conn, tid)
            row = conn.execute("SELECT * FROM sessions WHERE thread_id = ?", (tid,)).fetchone()
        return _row_to_record(row)

    def get_session(self, thread_id: str) -> SessionRecord | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        return _row_to_record(row) if row else None

    def get_active_session(self) -> SessionRecord | None:
        with self._session() as conn:
            active_id = self._get_persisted_active_id(conn)
            if not active_id:
                return None
            row = conn.execute(
                "SELECT * FROM sessions WHERE thread_id = ?",
                (active_id,),
            ).fetchone()
        return _row_to_record(row) if row else None

    def ensure_active_session(
        self,
        *,
        now: datetime | None = None,
        has_pending_interrupt: bool = False,
    ) -> tuple[SessionRecord, bool]:
        """Returns `(active_session, rotated)`. Never rotates during pending interrupt or empty turn 0."""
        current_dt = _utc_now(now)
        timeout = timedelta(minutes=self.idle_timeout_minutes)

        with self._lock:
            # First call on this SessionManager instance
            if self._active_thread_id is None:
                if self.new_on_startup:
                    return self.create_session(now=current_dt), True
                recent = self.list_sessions(limit=1, include_archived=False)
                if recent:
                    candidate = recent[0]
                    age = current_dt - _parse_iso(candidate.last_active_at)
                    if has_pending_interrupt or candidate.turn_count == 0 or age < timeout:
                        with self._session() as conn:
                            self._set_active_id(conn, candidate.thread_id)
                        return candidate, False
                return self.create_session(now=current_dt), True

            active = self.get_session(self._active_thread_id)
            if active is None or active.archived:
                return self.create_session(now=current_dt), True

            if has_pending_interrupt or active.turn_count == 0:
                return active, False

            age = current_dt - _parse_iso(active.last_active_at)
            if age >= timeout:
                return self.create_session(now=current_dt), True

            return active, False

    def record_turn(
        self,
        thread_id: str,
        transcript: str,
        *,
        domain: str = "",
        now: datetime | None = None,
    ) -> SessionRecord:
        ts = _format_iso(_utc_now(now))
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Session '{thread_id}' not found.")

            current_title = str(row["title"])
            new_title = (
                _sanitize_title(transcript)
                if current_title == _DEFAULT_TITLE and str(transcript or "").strip()
                else current_title
            )
            new_count = int(row["turn_count"]) + 1
            new_domain = str(domain).strip() or str(row["last_domain"] or "")
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, last_active_at = ?, turn_count = ?, last_domain = ?
                WHERE thread_id = ?
                """,
                (new_title, ts, new_count, new_domain, thread_id),
            )
            self._set_active_id(conn, thread_id)
            updated = conn.execute(
                "SELECT * FROM sessions WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        return _row_to_record(updated)

    def list_sessions(
        self,
        limit: int | None = None,
        *,
        include_archived: bool = False,
    ) -> list[SessionRecord]:
        max_rows = int(
            limit if limit is not None else getattr(config, "SESSION_LIST_DEFAULT_LIMIT", 15)
        )
        with self._session() as conn:
            if include_archived:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY last_active_at DESC LIMIT ?",
                    (max_rows,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE archived = 0 "
                    "ORDER BY last_active_at DESC LIMIT ?",
                    (max_rows,),
                ).fetchall()
        return [_row_to_record(row) for row in rows]

    def switch_session(
        self,
        query: str,
        *,
        now: datetime | None = None,
    ) -> tuple[SessionRecord | None, str, list[SessionRecord]]:
        """Resolves a session by exact thread_id, ordinal/relative keyword, or fuzzy title."""
        raw = str(query or "").strip()
        if not raw:
            return None, "none", []

        current_dt = _utc_now(now)
        ts = _format_iso(current_dt)

        def _activate(record: SessionRecord) -> SessionRecord:
            with self._session() as conn:
                conn.execute(
                    "UPDATE sessions SET last_active_at = ? WHERE thread_id = ?",
                    (ts, record.thread_id),
                )
                self._set_active_id(conn, record.thread_id)
                updated = conn.execute(
                    "SELECT * FROM sessions WHERE thread_id = ?",
                    (record.thread_id,),
                ).fetchone()
            return _row_to_record(updated)

        # 1. Exact thread_id match
        exact = self.get_session(raw)
        if exact is not None:
            return _activate(exact), "exact", [exact]

        recent = self.list_sessions(limit=50, include_archived=False)
        if not recent:
            return None, "none", []

        norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", "", raw)).strip().lower()

        # 2. Ordinal / relative keywords ("1", "2", "first", "latest", "last", "previous")
        if norm in {"latest", "last"}:
            target = recent[0]
            return _activate(target), "ordinal", [target]

        if norm == "previous":
            active_id = self._active_thread_id
            for rec in recent:
                if rec.thread_id != active_id:
                    return _activate(rec), "ordinal", [rec]
            return None, "none", []

        ordinal_idx = _ORDINAL_WORDS.get(norm)
        if ordinal_idx is None and norm.isdigit():
            ordinal_idx = int(norm)
        if ordinal_idx is not None:
            if 1 <= ordinal_idx <= len(recent):
                target = recent[ordinal_idx - 1]
                return _activate(target), "ordinal", [target]
            return None, "none", []

        # 3. Fuzzy match against session titles using token_set_ratio / WRatio
        scored: list[tuple[SessionRecord, float]] = []
        for rec in recent:
            title_l = rec.title.lower()
            score = max(
                float(fuzz.token_set_ratio(norm, title_l)),
                float(fuzz.WRatio(norm, title_l)),
            )
            scored.append((rec, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0].last_active_at), reverse=False)
        top_rec, top_score = scored[0]
        second_score = scored[1][1] if len(scored) > 1 else -1.0

        if top_score >= _SWITCH_FUZZY_MIN_SCORE and (
            len(scored) == 1 or (top_score - second_score) >= _SWITCH_FUZZY_MIN_MARGIN
        ):
            return _activate(top_rec), "fuzzy", [top_rec]

        if top_score >= _SWITCH_FUZZY_MIN_SCORE:
            amb = [rec for rec, sc in scored[:3] if sc >= _SWITCH_FUZZY_MIN_SCORE]
            return None, "ambiguous", amb

        return None, "none", []

    def rename_session(self, thread_id: str, new_title: str) -> SessionRecord | None:
        clean = _sanitize_title(new_title)
        with self._session() as conn:
            cursor = conn.execute(
                "UPDATE sessions SET title = ? WHERE thread_id = ?",
                (clean, thread_id),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM sessions WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        return _row_to_record(row) if row else None

    def archive_session(self, thread_id: str) -> bool:
        with self._session() as conn:
            cursor = conn.execute(
                "UPDATE sessions SET archived = 1 WHERE thread_id = ?",
                (thread_id,),
            )
            if self._active_thread_id == thread_id:
                self._active_thread_id = None
            return cursor.rowcount > 0
