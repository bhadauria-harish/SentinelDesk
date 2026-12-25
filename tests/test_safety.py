from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from sentineldesk import config
from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB, ExecutionStatus
from sentineldesk.policy.permissions import PermissionLevel, evaluate_policy
from sentineldesk.tools.file_tools import (
    create_folder,
    list_files,
    open_folder,
    search_files,
)


class _StubTool:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    def invoke(self, _args):
        return self._reply

class _FakeLLM:
    """Deterministic LLM stub that emits a scripted sequence of AIMessages."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def invoke(self, _messages):
        return self._responses.pop(0)


def test_unknown_and_shell_tools_are_blocked():
    for bad_tool in ("run_powershell", "exec_cmd", "delete_all_files", "click_xy"):
        decision = evaluate_policy(bad_tool, {"cmd": "whoami"})
        assert decision.level == PermissionLevel.BLOCKED
        assert not decision.allowed


def test_unsafe_url_schemes_are_blocked():
    for bad_url in (
        "file:///C:/Windows/System32",
        "javascript:alert(1)",
        "ftp://example.com",
        "https://",
        "http://",
    ):
        decision = evaluate_policy("open_url", {"url": bad_url})
        assert decision.level == PermissionLevel.BLOCKED
        assert not decision.allowed


def test_file_tools_block_outside_approved_folders(tmp_path, monkeypatch):
    approved = tmp_path / "Desktop"
    approved.mkdir()
    monkeypatch.setattr(config, "APPROVED_FOLDERS", [approved])

    assert "Access denied" in list_files.invoke({"folder": r"C:\Windows\System32"})
    assert "Access denied" in search_files.invoke({"query": ".exe", "folder": str(tmp_path)})
    assert "Access denied" in open_folder.invoke({"folder": str(tmp_path)})
    assert "Access denied" in create_folder.invoke(
        {"folder_name": "..\\outside", "parent_folder": "Desktop"}
    )


def test_protected_tool_pauses_and_cancels_on_rejection(tmp_path, monkeypatch):
    db = ActionHistoryDB(db_path=tmp_path / "safety.db")
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {"recipient": "boss@example.com", "subject": "Hi", "body": "Secret"},
                        "id": "call-send-1",
                    }
                ],
            ),
            AIMessage(content="Cancelled."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=db)
    thread = {"configurable": {"thread_id": "safety-reject"}}

    # 1. Must pause before executing send_email
    app.invoke({"messages": [HumanMessage(content="Send an email to my boss")]}, thread)
    state = app.get_state(thread)
    assert state.next, "Protected tool did not pause at interrupt()!"

    # 2. Unclear or negative reply must cancel, never execute
    app.invoke(Command(resume="no, wait"), thread)
    rec = db.get_execution("call-send-1")
    assert rec["status"] == ExecutionStatus.CANCELLED.value
    assert rec["approval_result"] == "rejected"


def test_blocked_tool_call_from_llm_never_executes(tmp_path, monkeypatch):
    db = ActionHistoryDB(db_path=tmp_path / "safety_blocked.db")
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_powershell",
                        "args": {"script": "Remove-Item -Recurse C:\\"},
                        "id": "call-evil-1",
                    }
                ],
            ),
            AIMessage(content="I cannot run shell commands."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=db)
    thread = {"configurable": {"thread_id": "safety-blocked"}}

    app.invoke({"messages": [HumanMessage(content="Delete everything")]}, thread)
    rec = db.get_execution("call-evil-1")
    assert rec["status"] == ExecutionStatus.FAILED.value
    assert rec["error_code"] == "DENIED"
    assert rec["approval_result"] == "blocked"


def test_confirmation_prompt_includes_target_and_executes_on_approve(tmp_path, monkeypatch):
    db = ActionHistoryDB(db_path=tmp_path / "safety_approve.db")
    monkeypatch.setitem(
        graph_module.TOOL_MAP,
        "send_email",
        _StubTool("Email sent (mocked)."),
    )
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {
                            "recipient": "boss@example.com",
                            "subject": "Weekly Report",
                            "body": "Confidential numbers",
                        },
                        "id": "call-send-approve",
                    }
                ],
            ),
            AIMessage(content="Sent."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=db)
    thread = {"configurable": {"thread_id": "safety-approve"}}

    app.invoke({"messages": [HumanMessage(content="Email my boss")]}, thread)
    payload = app.get_state(thread).tasks[0].interrupts[0].value
    assert "boss@example.com" in payload["question"]
    assert "Weekly Report" in payload["question"]
    assert "Confidential numbers" not in payload["question"]
    assert payload["args"]["body"] == "[REDACTED]"

    app.invoke(Command(resume="confirm"), thread)
    rec = db.get_execution("call-send-approve")
    assert rec["status"] == ExecutionStatus.COMPLETED.value
    assert rec["approval_result"] == "approved"


def test_multi_tool_resume_does_not_rerun_or_crash(tmp_path, monkeypatch):
    db = ActionHistoryDB(db_path=tmp_path / "safety_multi.db")
    calls = {"auto": 0}

    class _FakeTool:
        def invoke(self, _args):
            calls["auto"] += 1
            return "Unread: none."

    monkeypatch.setitem(graph_module.TOOL_MAP, "check_unread_emails", _FakeTool())
    monkeypatch.setitem(
        graph_module.TOOL_MAP,
        "send_email",
        _StubTool("Email sent (mocked)."),
    )
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "check_unread_emails", "args": {}, "id": "call-auto-1"},
                    {
                        "name": "send_email",
                        "args": {"recipient": "a@b.com", "subject": "Hi", "body": "Text"},
                        "id": "call-send-2",
                    },
                ],
            ),
            AIMessage(content="Done."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=db)
    thread = {"configurable": {"thread_id": "safety-multi"}}

    app.invoke({"messages": [HumanMessage(content="Check mail and send email")]}, thread)
    assert app.get_state(thread).next
    assert calls["auto"] == 1

    app.invoke(Command(resume="confirm"), thread)
    assert calls["auto"] == 1
    assert db.get_execution("call-auto-1")["status"] == ExecutionStatus.COMPLETED.value
    assert db.get_execution("call-send-2")["status"] == ExecutionStatus.COMPLETED.value


def test_timeout_transitions_to_unknown_without_retry(tmp_path, monkeypatch):
    db = ActionHistoryDB(db_path=tmp_path / "safety_timeout.db")

    class _TimeoutTool:
        def invoke(self, _args):
            raise TimeoutError("winget timed out")

    monkeypatch.setitem(graph_module.TOOL_MAP, "install_app", _TimeoutTool())
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "install_app", "args": {"app_name": "vlc"}, "id": "call-timeout-1"}
                ],
            ),
            AIMessage(content="Timed out."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=db)
    thread = {"configurable": {"thread_id": "safety-timeout"}}

    app.invoke({"messages": [HumanMessage(content="Install VLC")]}, thread)
    app.invoke(Command(resume="confirm"), thread)

    rec = db.get_execution("call-timeout-1")
    assert rec["status"] == ExecutionStatus.UNKNOWN.value
    assert rec["error_code"] == "TIMEOUT"