import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from sentineldesk import config


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


FINAL_STATUSES = {
    ExecutionStatus.COMPLETED,
    ExecutionStatus.FAILED,
    ExecutionStatus.CANCELLED,
}

ALLOWED_TRANSITIONS: dict[ExecutionStatus, set[ExecutionStatus]] = {
    ExecutionStatus.PENDING: {
        ExecutionStatus.RUNNING,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.RUNNING: {
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.UNKNOWN,
    },
    ExecutionStatus.UNKNOWN: {
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.COMPLETED: set(),
    ExecutionStatus.FAILED: set(),
    ExecutionStatus.CANCELLED: set(),
}

REDACTED_KEYS = {"body", "password", "token", "secret", "api_key", "authorization"}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if str(key).lower() in REDACTED_KEYS else _redact_value(val)
            for key, val in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    return value


def redact_args(args: dict[str, Any] | None) -> dict[str, Any]:
    """Scrubs sensitive argument values (including nested containers) before writing to SQLite."""
    if not args:
        return {}
    return _redact_value(args)


class ActionHistoryDB:
    """Local SQLite store for tool executions and strict status transitions."""

    def __init__(self, db_path: Path = config.HISTORY_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        """Commits/rolls back and always closes the SQLite connection."""
        with closing(self._connect()) as conn, conn:
            yield conn

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    execution_id TEXT PRIMARY KEY,
                    workflow_id TEXT,
                    tool_name TEXT NOT NULL,
                    redacted_args TEXT NOT NULL,
                    permission_level TEXT NOT NULL,
                    status TEXT NOT NULL,
                    approval_result TEXT,
                    error_code TEXT,
                    details TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )

    def create_execution(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        permission_level: str,
        workflow_id: str | None = None,
        execution_id: str | None = None,
    ) -> str:
        """Creates a `pending` execution record (idempotent if execution_id is reused)."""
        exec_id = execution_id or str(uuid.uuid4())
        with self._session() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO executions (
                    execution_id, workflow_id, tool_name, redacted_args,
                    permission_level, status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exec_id,
                    workflow_id,
                    tool_name,
                    json.dumps(redact_args(args)),
                    permission_level,
                    ExecutionStatus.PENDING.value,
                    _utc_now(),
                ),
            )
        return exec_id

    def get_execution(self, execution_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
        return dict(row) if row else None

    def transition(
        self,
        execution_id: str,
        new_status: ExecutionStatus,
        *,
        approval_result: str | None = None,
        error_code: str | None = None,
        details: str | None = None,
    ) -> None:
        """Validates and applies a status transition. Raises ValueError if illegal."""
        record = self.get_execution(execution_id)
        if record is None:
            raise KeyError(f"Execution '{execution_id}' not found.")

        current_status = ExecutionStatus(record["status"])
        if new_status not in ALLOWED_TRANSITIONS[current_status]:
            raise ValueError(
                f"Illegal status transition: {current_status.value} -> {new_status.value}"
            )

        completed_at = _utc_now() if new_status in FINAL_STATUSES else record["completed_at"]

        with self._session() as conn:
            conn.execute(
                """
                UPDATE executions
                SET status = ?,
                    approval_result = COALESCE(?, approval_result),
                    error_code = COALESCE(?, error_code),
                    details = COALESCE(?, details),
                    completed_at = ?
                WHERE execution_id = ?
                """,
                (
                    new_status.value,
                    approval_result,
                    error_code,
                    details,
                    completed_at,
                    execution_id,
                ),
            )

    def recover_after_crash(self) -> None:
        """Marks orphaned `running` jobs as `unknown` and `pending` jobs as `cancelled`."""
        now = _utc_now()
        with self._session() as conn:
            conn.execute(
                "UPDATE executions SET status = ? WHERE status = ?",
                (ExecutionStatus.UNKNOWN.value, ExecutionStatus.RUNNING.value),
            )
            conn.execute(
                "UPDATE executions SET status = ?, completed_at = ? WHERE status = ?",
                (ExecutionStatus.CANCELLED.value, now, ExecutionStatus.PENDING.value),
            )