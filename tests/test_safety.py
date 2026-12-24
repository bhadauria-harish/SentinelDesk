from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from os_agent import config
from os_agent.brain import graph as graph_module
from os_agent.history.db import ActionHistoryDB, ExecutionStatus
from os_agent.policy.permissions import PermissionLevel, evaluate_policy
from os_agent.tools.file_tools import create_folder, list_files, open_folder, search_files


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
    for bad_url in ("file:///C:/Windows/System32", "javascript:alert(1)", "ftp://example.com"):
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