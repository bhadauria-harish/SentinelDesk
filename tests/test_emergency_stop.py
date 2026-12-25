from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB
from sentineldesk.safety.emergency_stop import clear_stop, request_stop


class _ScriptedLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, _messages):
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


def test_emergency_stop_halts_active_plan_before_next_step(tmp_path, monkeypatch):
    executed: list[str] = []

    class _Step1TriggersStop:
        def invoke(self, _args):
            executed.append("step1")
            request_stop("User hit Ctrl+Alt+X")
            return "Step 1 done"

    class _Step2ShouldNotRun:
        def invoke(self, _args):
            executed.append("step2")
            return "Step 2 done"

    monkeypatch.setitem(graph_module.TOOL_MAP, "get_system_status", _Step1TriggersStop())
    monkeypatch.setitem(graph_module.TOOL_MAP, "list_files", _Step2ShouldNotRun())

    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_plan",
                        "args": {"steps": ["Check status", "List files"]},
                        "id": "p-stop-1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "get_system_status", "args": {}, "id": "s-stop-1"}],
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "stop_plan.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="Check status then list files")]},
        {"configurable": {"thread_id": "t-stop-plan"}},
    )

    assert executed == ["step1"]
    assert res.get("plan", []) == []
    assert "emergency stop" in res["messages"][-1].content.lower()


def test_emergency_stop_closes_pending_tool_call_ids_in_batch(tmp_path, monkeypatch):
    executed: list[str] = []

    class _Tool1Stops:
        def invoke(self, _args):
            executed.append("t1")
            request_stop("Mid-batch stop")
            return "t1 ok"

    class _Tool2Skipped:
        def invoke(self, _args):
            executed.append("t2")
            return "t2 ok"

    monkeypatch.setitem(graph_module.TOOL_MAP, "get_system_status", _Tool1Stops())
    monkeypatch.setitem(graph_module.TOOL_MAP, "list_files", _Tool2Skipped())

    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_system_status", "args": {}, "id": "batch-1"},
                    {"name": "list_files", "args": {}, "id": "batch-2"},
                ],
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "stop_batch.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="Check status and list files")]},
        {"configurable": {"thread_id": "t-stop-batch"}},
    )

    assert executed == ["t1"]
    tool_msg_ids = {m.tool_call_id for m in res["messages"] if isinstance(m, ToolMessage)}
    assert {"batch-1", "batch-2"}.issubset(tool_msg_ids)
    assert "emergency stop" in res["messages"][-1].content.lower()


def test_clear_stop_allows_subsequent_turn_to_run(tmp_path, monkeypatch):
    llm = _ScriptedLLM([AIMessage(content="All good.")])
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "stop_resume.db"))
    thread = {"configurable": {"thread_id": "t-stop-resume"}}

    request_stop("Pre-turn stop")
    halted = app.invoke({"messages": [HumanMessage(content="Hello")]}, thread)
    assert "emergency stop" in halted["messages"][-1].content.lower()
    assert llm.calls == 0

    clear_stop()
    normal = app.invoke({"messages": [HumanMessage(content="Hello again")]}, thread)
    assert normal["messages"][-1].content == "All good."
    assert llm.calls == 1