import subprocess

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB, ExecutionStatus
from sentineldesk.tools import winget_tools


class _DailyQuotaError(Exception):
    def __init__(self) -> None:
        super().__init__(
            "Error code: 429 - Rate limit reached for requests per day (RPD): Limit 100, Used 100"
        )
        self.status_code = 429


class _ScriptedLLM:
    def __init__(self, outcomes: list) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, _messages):
        outcome = self._outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_daily_quota_fails_fast_without_sleeping(tmp_path, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(graph_module.time, "sleep", sleeps.append)

    fake_llm = _ScriptedLLM([_DailyQuotaError()])
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "rpd.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="Open Calculator")]},
        {"configurable": {"thread_id": "rpd-fail-fast"}},
    )

    assert "daily api limit" in res["messages"][-1].content.lower()
    assert fake_llm.calls == 1
    assert sleeps == []


def test_winget_timeout_reraises_and_records_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(winget_tools.shutil, "which", lambda _name: r"C:\Windows\System32\winget.exe")

    def _raise_timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=["winget", "install"], timeout=180)

    monkeypatch.setattr(winget_tools.subprocess, "run", _raise_timeout)

    with pytest.raises(subprocess.TimeoutExpired):
        winget_tools.install_app.invoke({"app_name": "vlc"})

    db = ActionHistoryDB(db_path=tmp_path / "winget_to.db")
    fake_llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "install_app", "args": {"app_name": "vlc"}, "id": "call-winget-to-1"}
                ],
            ),
            AIMessage(content="Install outcome is unknown."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=db)
    thread = {"configurable": {"thread_id": "winget-timeout"}}

    app.invoke({"messages": [HumanMessage(content="Install VLC")]}, thread)
    app.invoke(Command(resume="confirm"), thread)

    rec = db.get_execution("call-winget-to-1")
    assert rec["status"] == ExecutionStatus.UNKNOWN.value
    assert rec["error_code"] == "TIMEOUT"