from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB, ExecutionStatus
from sentineldesk.policy.permissions import evaluate_policy


class _ScriptedLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, _messages):
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


def test_create_plan_policy_allowed_without_confirmation():
    decision = evaluate_policy("create_plan", {"steps": ["Check emails", "Read latest"]})
    assert decision.allowed
    assert not decision.requires_confirmation


def test_fast_path_single_step_skips_planner(tmp_path, monkeypatch):
    calls: list[str] = []

    class _FakeStatusTool:
        name = "get_system_status"

        def invoke(self, _args):
            calls.append("status")
            return "CPU 12%, RAM 40%."

    monkeypatch.setitem(graph_module.TOOL_MAP, "get_system_status", _FakeStatusTool())
    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "get_system_status", "args": {}, "id": "fast-1"}],
            ),
            AIMessage(content="CPU is at 12 percent."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "fast.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="System status")]},
        {"configurable": {"thread_id": "t-fast"}},
    )
    assert calls == ["status"]
    assert llm.calls == 2
    assert res.get("plan", []) == []


def test_multi_step_plan_happy_path_and_approval_gate(tmp_path, monkeypatch):
    executed: list[str] = []

    class _FakeCheck:
        def invoke(self, _args):
            executed.append("check")
            return "<untrusted_email_content>id=m1 From: rahul@example.com</untrusted_email_content>"

    class _FakeSend:
        def invoke(self, args):
            executed.append(f"send:{args['recipient']}")
            return f"Sent to {args['recipient']}"

    monkeypatch.setitem(graph_module.TOOL_MAP, "check_unread_emails", _FakeCheck())
    monkeypatch.setitem(graph_module.TOOL_MAP, "send_email", _FakeSend())

    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_plan",
                        "args": {"steps": ["Check unread emails", "Send reply to Rahul"]},
                        "id": "p-1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_unread_emails", "args": {}, "id": "s-1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {
                            "recipient": "rahul@example.com",
                            "subject": "Re: Update",
                            "body": "Got it.",
                        },
                        "id": "s-2",
                    }
                ],
            ),
            AIMessage(content="Checked your inbox and sent the reply to Rahul."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "plan.db"))
    thread = {"configurable": {"thread_id": "t-plan"}}

    paused = app.invoke(
        {"messages": [HumanMessage(content="Check Rahul's email and send a reply")]},
        thread,
    )
    assert "__interrupt__" in paused
    assert "rahul@example.com" in paused["__interrupt__"][0].value["question"]
    assert executed == ["check"]

    done = app.invoke(Command(resume="confirm"), thread)
    assert executed == ["check", "send:rahul@example.com"]
    assert done.get("plan", []) == []
    assert "sent the reply" in done["messages"][-1].content.lower()


def test_plan_halts_immediately_on_unknown_timeout(tmp_path, monkeypatch):
    executed: list[str] = []

    class _TimeoutSend:
        def invoke(self, _args):
            executed.append("send")
            raise TimeoutError("SMTP timed out")

    monkeypatch.setitem(graph_module.TOOL_MAP, "send_email", _TimeoutSend())

    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_plan",
                        "args": {"steps": ["Send email", "Check unread emails"]},
                        "id": "p-to",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {"recipient": "a@b.com", "subject": "Hi", "body": "x"},
                        "id": "s-to-1",
                    }
                ],
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    db = ActionHistoryDB(db_path=tmp_path / "plan_to.db")
    app = graph_module.build_graph(history_db=db)
    thread = {"configurable": {"thread_id": "t-plan-to"}}

    app.invoke({"messages": [HumanMessage(content="Send email then check inbox")]}, thread)
    res = app.invoke(Command(resume="confirm"), thread)

    assert executed == ["send"]
    assert llm.calls == 2  # Did NOT advance to step 2
    assert db.get_execution("s-to-1")["status"] == ExecutionStatus.UNKNOWN.value
    assert res.get("plan", []) == []
    assert "unknown outcome" in res["messages"][-1].content.lower()


def test_plan_cancel_halts_remaining_steps(tmp_path, monkeypatch):
    executed: list[str] = []

    class _NeverRunCheck:
        def invoke(self, _args):
            executed.append("check")
            return "Unread emails"

    monkeypatch.setitem(graph_module.TOOL_MAP, "check_unread_emails", _NeverRunCheck())

    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_plan",
                        "args": {"steps": ["Send email", "Check unread emails"]},
                        "id": "p-cancel",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {"recipient": "a@b.com", "subject": "Hi", "body": "x"},
                        "id": "s-cancel-1",
                    }
                ],
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "cancel.db"))
    thread = {"configurable": {"thread_id": "t-plan-cancel"}}

    app.invoke({"messages": [HumanMessage(content="Send email then check inbox")]}, thread)
    res = app.invoke(Command(resume="cancel"), thread)

    assert executed == []
    assert res.get("plan", []) == []
    assert "stopped the remaining steps" in res["messages"][-1].content.lower()


def test_plan_enforces_max_steps_and_single_replan(tmp_path, monkeypatch):
    class _FailingCheck:
        def invoke(self, _args):
            raise RuntimeError("boom")

    monkeypatch.setitem(graph_module.TOOL_MAP, "check_unread_emails", _FailingCheck())

    llm = _ScriptedLLM(
        [
            # Rejected (>6 steps)
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "create_plan", "args": {"steps": [f"s{i}" for i in range(7)]}, "id": "p-bad"}
                ],
            ),
            # Valid 2-step plan
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "create_plan", "args": {"steps": ["Check inbox", "List files"]}, "id": "p-ok"}
                ],
            ),
            # Step 1 fails
            AIMessage(
                content="",
                tool_calls=[{"name": "check_unread_emails", "args": {}, "id": "s-fail-1"}],
            ),
            # Replan #1 (allowed)
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "create_plan", "args": {"steps": ["Retry inbox", "List files"]}, "id": "p-replan"}
                ],
            ),
            # Replanned step 1 fails again -> halt (no second replan)
            AIMessage(
                content="",
                tool_calls=[{"name": "check_unread_emails", "args": {}, "id": "s-fail-2"}],
            ),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "replan.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="Do several things")]},
        {"configurable": {"thread_id": "t-replan"}},
    )

    assert res.get("plan", []) == []
    assert llm.calls == 5
    assert "stopped the remaining steps" in res["messages"][-1].content.lower()


def test_create_plan_defers_sibling_tool_calls(tmp_path, monkeypatch):
    executed: list[str] = []

    class _FakeCheck:
        def invoke(self, _args):
            executed.append("check")
            return "inbox"

    monkeypatch.setitem(graph_module.TOOL_MAP, "check_unread_emails", _FakeCheck())

    llm = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "create_plan", "args": {"steps": ["Check inbox"]}, "id": "p-sib"},
                    {"name": "check_unread_emails", "args": {}, "id": "sib-call"},
                ],
            ),
            AIMessage(content="Ready? Let me pause."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "sib.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="Check inbox later")]},
        {"configurable": {"thread_id": "t-sib"}},
    )

    assert executed == []
    assert res.get("plan", []) == []