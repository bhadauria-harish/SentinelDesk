import json

import pytest

from sentineldesk.history.db import ActionHistoryDB, ExecutionStatus


def test_create_and_redact_sensitive_args(tmp_path):
    db = ActionHistoryDB(db_path=tmp_path / "test_history.db")
    exec_id = db.create_execution(
        tool_name="send_email",
        args={"recipient": "rahul@example.com", "body": "Secret project details", "token": "xyz"},
        permission_level="DUAL_APPROVAL",
    )

    rec = db.get_execution(exec_id)
    assert rec["status"] == ExecutionStatus.PENDING.value
    stored_args = json.loads(rec["redacted_args"])
    assert stored_args["recipient"] == "rahul@example.com"
    assert stored_args["body"] == "[REDACTED]"
    assert stored_args["token"] == "[REDACTED]"


def test_valid_transitions(tmp_path):
    db = ActionHistoryDB(db_path=tmp_path / "test_history.db")
    exec_id = db.create_execution("open_application", {"app_name": "Calculator"}, "AUTO")

    db.transition(exec_id, ExecutionStatus.RUNNING, approval_result="auto")
    db.transition(exec_id, ExecutionStatus.COMPLETED)

    rec = db.get_execution(exec_id)
    assert rec["status"] == ExecutionStatus.COMPLETED.value
    assert rec["completed_at"] is not None


def test_final_status_cannot_mutate(tmp_path):
    db = ActionHistoryDB(db_path=tmp_path / "test_history.db")
    exec_id = db.create_execution("open_application", {}, "AUTO")
    db.transition(exec_id, ExecutionStatus.RUNNING)
    db.transition(exec_id, ExecutionStatus.COMPLETED)

    with pytest.raises(ValueError, match="Illegal status transition"):
        db.transition(exec_id, ExecutionStatus.RUNNING)


def test_crash_recovery(tmp_path):
    db = ActionHistoryDB(db_path=tmp_path / "test_history.db")
    running_id = db.create_execution("send_email", {}, "DUAL_APPROVAL")
    db.transition(running_id, ExecutionStatus.RUNNING)
    pending_id = db.create_execution("open_application", {}, "AUTO")

    db.recover_after_crash()

    assert db.get_execution(running_id)["status"] == ExecutionStatus.UNKNOWN.value
    assert db.get_execution(pending_id)["status"] == ExecutionStatus.CANCELLED.value


def test_redact_nested_sensitive_args(tmp_path):
    db = ActionHistoryDB(db_path=tmp_path / "test_nested.db")
    exec_id = db.create_execution(
        tool_name="send_email",
        args={
            "recipient": "a@example.com",
            "meta": {"token": "nested-secret", "headers": [{"authorization": "Bearer x"}]},
        },
        permission_level="DUAL_APPROVAL",
    )

    stored = json.loads(db.get_execution(exec_id)["redacted_args"])
    assert stored["meta"]["token"] == "[REDACTED]"
    assert stored["meta"]["headers"][0]["authorization"] == "[REDACTED]"
    assert stored["recipient"] == "a@example.com"