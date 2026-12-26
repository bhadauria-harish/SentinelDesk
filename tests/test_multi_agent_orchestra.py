from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.types import Command
from pydantic import BaseModel

from sentineldesk import config
from sentineldesk.brain import graph as graph_module
from sentineldesk.brain.specialists import (
    BUILTIN_TOOL_DOMAINS,
    SPECIALIST_DOMAINS,
    partition_tools_by_domain,
)
from sentineldesk.brain.supervisor import route_to_domain
from sentineldesk.context.workstation import WorkstationContext
from sentineldesk.history.db import ActionHistoryDB, ExecutionStatus
from sentineldesk.history.sessions import SessionManager
from sentineldesk.policy import permissions
from sentineldesk.safety import emergency_stop
from sentineldesk.tools import browser_tools


class _NoArgs(BaseModel):
    pass


class _ScriptedLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Done.")


def test_partition_tools_covers_all_builtins_and_routes_mcp_by_server_prefix():
    gh_tool = StructuredTool(
        name="github_search_repositories",
        description="Search repos",
        args_schema=_NoArgs,
        func=lambda: "ok",
    )
    cal_tool = StructuredTool(
        name="calendar_list_events",
        description="List events",
        args_schema=_NoArgs,
        func=lambda: "ok",
    )
    buckets = partition_tools_by_domain([*graph_module.TOOLS, gh_tool, cal_tool])

    builtin_names = {t.name for t in graph_module.TOOLS}
    assert builtin_names == set(BUILTIN_TOOL_DOMAINS.keys())

    # Every non-create_plan builtin lives in exactly one specialist domain
    assigned = [t.name for d in SPECIALIST_DOMAINS for t in buckets[d]]
    assert len(assigned) == len(set(assigned))
    assert builtin_names - {"create_plan"} <= set(assigned)

    # MCP routing by server prefix
    assert "github_search_repositories" in {t.name for t in buckets["dev"]}
    assert "calendar_list_events" in {t.name for t in buckets["comms"]}
    assert "direct" in buckets and buckets["direct"] == []

    # Cross-domain isolation check
    assert "send_email" not in {t.name for t in buckets["dev"]}
    assert "dispatch_coding_task" not in {t.name for t in buckets["comms"]}
    assert "web_open_item" not in {t.name for t in buckets["system"]}


def test_supervisor_fast_paths_contextual_web_index_and_scroll():
    spy_llm = _ScriptedLLM([AIMessage(content="multi")])

    pw_ctx = WorkstationContext(
        foreground_window_title="YouTube - Chromium",
        foreground_process="chrome.exe",
        playwright_active=True,
        playwright_title="YouTube",
        indexed_items_count=3,
    )
    domain, reason = route_to_domain("open 2nd video", pw_ctx, llm_classifier=spy_llm)
    assert domain == "web" and reason == "fast_path_web_index"
    assert spy_llm.calls == 0

    regular_ctx = WorkstationContext(
        foreground_window_title="Docs - Google Chrome",
        foreground_process="chrome.exe",
        playwright_active=False,
    )
    scroll_dom, scroll_reason = route_to_domain("scroll down", regular_ctx, llm_classifier=spy_llm)
    assert scroll_dom == "system" and scroll_reason == "fast_path_system_scroll"
    assert spy_llm.calls == 0

    # Multi-clause command must bypass fast-path and invoke supervisor LLM
    multi_dom, multi_reason = route_to_domain(
        "open 2nd video and send an email",
        pw_ctx,
        llm_classifier=spy_llm,
    )
    assert multi_dom == "multi" and multi_reason == "llm_classifier"
    assert spy_llm.calls == 1


def test_specialist_nodes_only_bind_scoped_tools(tmp_path, monkeypatch):
    bound_tool_sets: list[list[str]] = []

    def _spy_build_llm(tools=None):
        bound_tool_sets.append([t.name for t in (tools or [])])
        return _ScriptedLLM([AIMessage(content="ok")])

    monkeypatch.setattr(graph_module, "_build_llm", _spy_build_llm)
    db = ActionHistoryDB(db_path=tmp_path / "bind_scope.db")
    graph_module.build_graph(history_db=db, multi_agent=True)

    # First 6 calls: system, web, comms, dev, direct, multi (plus classifier=0 tools)
    system_tools, web_tools, comms_tools, dev_tools, direct_tools, multi_tools = bound_tool_sets[:6]
    assert direct_tools == []
    assert "open_application" in system_tools and "send_email" not in system_tools
    assert "web_open_item" in web_tools and "dispatch_coding_task" not in web_tools
    assert "send_email" in comms_tools and "web_click" not in comms_tools
    assert "dispatch_coding_task" in dev_tools and "send_email" not in dev_tools
    assert "create_plan" in multi_tools


def test_tool_executor_blocks_hallucinated_cross_domain_tool_call(tmp_path, monkeypatch):
    executed: list[str] = []

    class _ExplodingStub:
        def invoke(self, _args):
            executed.append("ran")
            raise AssertionError("Cross-domain tool call MUST NEVER execute!")

    monkeypatch.setitem(graph_module.TOOL_MAP, "dispatch_coding_task", _ExplodingStub())
    monkeypatch.setitem(graph_module.TOOL_MAP, "send_email", _ExplodingStub())

    # 1. comms tries to call dispatch_coding_task
    def _build_comms_llm(tools=None):
        names = {t.name for t in (tools or [])}
        if "send_email" in names and "create_plan" not in names:
            return _ScriptedLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "cross-dev-1", "name": "dispatch_coding_task", "args": {"task": "hi"}}
                        ],
                    ),
                    AIMessage(content="Blocked."),
                ]
            )
        return _ScriptedLLM([AIMessage(content="Blocked.")])

    monkeypatch.setattr(graph_module, "_build_llm", _build_comms_llm)
    db = ActionHistoryDB(db_path=tmp_path / "cross_domain.db")
    app1 = graph_module.build_graph(
        history_db=db,
        multi_agent=True,
        supervisor_llm=_ScriptedLLM([AIMessage(content="comms")]),
    )
    app1.invoke(
        {"messages": [HumanMessage(content="check mail")]},
        {"configurable": {"thread_id": "cross-1"}},
    )
    rec1 = db.get_execution("cross-dev-1")
    assert rec1 is not None
    assert rec1["status"] == ExecutionStatus.FAILED.value
    assert rec1["error_code"] == "DENIED"

    # 2. web tries to call send_email
    def _build_web_llm(tools=None):
        names = {t.name for t in (tools or [])}
        if "web_open_item" in names and "create_plan" not in names:
            return _ScriptedLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "cross-comms-1",
                                "name": "send_email",
                                "args": {"recipient": "x@example.com", "subject": "Hi"},
                            }
                        ],
                    ),
                    AIMessage(content="Blocked."),
                ]
            )
        return _ScriptedLLM([AIMessage(content="Blocked.")])

    monkeypatch.setattr(graph_module, "_build_llm", _build_web_llm)
    app2 = graph_module.build_graph(
        history_db=db,
        multi_agent=True,
        supervisor_llm=_ScriptedLLM([AIMessage(content="web")]),
    )
    app2.invoke(
        {"messages": [HumanMessage(content="browse")]},
        {"configurable": {"thread_id": "cross-2"}},
    )
    rec2 = db.get_execution("cross-comms-1")
    assert rec2 is not None
    assert rec2["status"] == ExecutionStatus.FAILED.value
    assert rec2["error_code"] == "DENIED"
    assert executed == []


def test_all_specialists_enforce_shared_default_deny_and_interrupts(tmp_path, monkeypatch):
    # Populate indexed item [1] = "Submit payment" (APPROVAL)
    browser_tools._format_snapshot(
        {
            "url": "https://shop.example.com/pay",
            "title": "Checkout",
            "elements": [
                {"id": 1, "tag": "button", "role": "button", "label": "Submit payment", "is_submit": True}
            ],
            "text_snippet": "Pay now",
        }
    )
    assert permissions.evaluate_policy("web_open_item", {"index": 1}).requires_confirmation

    cases = [
        ("comms", "send_email", {"recipient": "a@example.com", "subject": "Hi", "body": "x"}, "c-1"),
        (
            "dev",
            "dispatch_coding_task",
            {"task": "refactor", "mode": "edit", "project_dir": "."},
            "d-1",
        ),
        ("web", "web_open_item", {"index": 1}, "w-1"),
    ]
    db = ActionHistoryDB(db_path=tmp_path / "all_spec_int.db")

    for domain, tool_name, args, call_id in cases:
        def _factory(tools=None, _dn=domain, _tn=tool_name, _args=args, _cid=call_id):
            names = {t.name for t in (tools or [])}
            if _tn in names and "create_plan" not in names:
                return _ScriptedLLM(
                    [
                        AIMessage(content="", tool_calls=[{"id": _cid, "name": _tn, "args": _args}]),
                        AIMessage(content="Cancelled."),
                    ]
                )
            return _ScriptedLLM([AIMessage(content="ok")])

        monkeypatch.setattr(graph_module, "_build_llm", _factory)
        app = graph_module.build_graph(
            history_db=db,
            multi_agent=True,
            supervisor_llm=_ScriptedLLM([AIMessage(content=domain)]),
        )
        cfg = {"configurable": {"thread_id": f"int-{domain}"}}
        app.invoke({"messages": [HumanMessage(content="do action")]}, cfg)
        assert app.get_state(cfg).next, f"Specialist '{domain}' failed to pause on '{tool_name}'"
        app.invoke(Command(resume="cancel"), cfg)
        assert db.get_execution(call_id)["status"] == ExecutionStatus.CANCELLED.value


def test_multi_domain_plan_and_emergency_stop_halt_cleanly(tmp_path, monkeypatch):
    class _StopAfterStep1:
        def invoke(self, _args):
            emergency_stop.request_stop()
            return "CPU 12%"

    monkeypatch.setitem(graph_module.TOOL_MAP, "get_system_status", _StopAfterStep1())

    def _build_multi_llm(tools=None):
        names = {t.name for t in (tools or [])}
        if "create_plan" in names:
            return _ScriptedLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "p-multi",
                                "name": "create_plan",
                                "args": {"steps": ["Check system status", "Draft email"]},
                            }
                        ],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "s1-cpu", "name": "get_system_status", "args": {}}],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "s2-draft",
                                "name": "draft_email",
                                "args": {"recipient": "a@example.com", "subject": "S", "body": "B"},
                            }
                        ],
                    ),
                ]
            )
        return _ScriptedLLM([AIMessage(content="ok")])

    monkeypatch.setattr(graph_module, "_build_llm", _build_multi_llm)
    db = ActionHistoryDB(db_path=tmp_path / "multi_stop.db")
    app = graph_module.build_graph(
        history_db=db,
        multi_agent=True,
        supervisor_llm=_ScriptedLLM([AIMessage(content="multi")]),
    )
    cfg = {"configurable": {"thread_id": "multi-stop-t"}}
    result = app.invoke({"messages": [HumanMessage(content="check cpu and email")]}, cfg)
    assert "emergency stop" in result["messages"][-1].content.lower()
    assert db.get_execution("s2-draft") is None


def test_tool_round_cap_prevents_infinite_specialist_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GRAPH_MAX_TOOL_ROUNDS", 2)
    calls = 0

    class _CountingTool:
        def invoke(self, _args):
            nonlocal calls
            calls += 1
            return "CPU 5%"

    monkeypatch.setitem(graph_module.TOOL_MAP, "get_system_status", _CountingTool())

    class _LoopingLLM:
        def invoke(self, _messages):
            return AIMessage(
                content="",
                tool_calls=[{"id": f"loop-{calls}", "name": "get_system_status", "args": {}}],
            )

    monkeypatch.setattr(graph_module, "_build_llm", lambda _tools=None: _LoopingLLM())
    db = ActionHistoryDB(db_path=tmp_path / "loop_cap.db")
    app = graph_module.build_graph(
        history_db=db,
        multi_agent=True,
        supervisor_llm=_ScriptedLLM([AIMessage(content="system")]),
    )
    cfg = {"configurable": {"thread_id": "loop-cap-t"}, "recursion_limit": 20}
    result = app.invoke({"messages": [HumanMessage(content="loop cpu")]}, cfg)
    assert calls == 2
    assert "maximum tool rounds" in result["messages"][-1].content.lower()


def test_sqlite_strict_msgpack_checkpoint_roundtrip_with_specialist_state(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINT_STRICT_MSGPACK", True)
    send_calls = 0

    class _SendStub:
        def invoke(self, _args):
            nonlocal send_calls
            send_calls += 1
            return "Sent."

    monkeypatch.setitem(graph_module.TOOL_MAP, "send_email", _SendStub())

    def _factory(tools=None):
        names = {t.name for t in (tools or [])}
        if "send_email" in names and "create_plan" not in names:
            return _ScriptedLLM(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "mp-send-1",
                                "name": "send_email",
                                "args": {"recipient": "a@example.com", "subject": "Hi", "body": "B"},
                            }
                        ],
                    ),
                    AIMessage(content="Email sent."),
                ]
            )
        return _ScriptedLLM([AIMessage(content="ok")])

    monkeypatch.setattr(graph_module, "_build_llm", _factory)
    sm = SessionManager(tmp_path / "sess.db", new_on_startup=True)
    rec = sm.create_session(thread_id="strict-spec-thread")
    db = ActionHistoryDB(db_path=tmp_path / "sess.db")
    cp, conn = graph_module.create_sqlite_checkpointer(tmp_path / "cp.db")
    try:
        app = graph_module.build_graph(
            history_db=db,
            checkpointer=cp,
            multi_agent=True,
            supervisor_llm=_ScriptedLLM([AIMessage(content="comms")]),
        )
        cfg = {"configurable": {"thread_id": rec.thread_id}}
        app.invoke({"messages": [HumanMessage(content="send email to a")]}, cfg)
        paused = app.get_state(cfg)
        assert paused.next
        assert paused.values["active_specialist"] == "comms"

        app.invoke(Command(resume="confirm"), cfg)
        assert send_calls == 1
        final_state = app.get_state(cfg)
        sm.record_turn(
            rec.thread_id,
            "send email to a",
            domain=final_state.values["active_specialist"],
        )
        assert sm.get_session(rec.thread_id).last_domain == "comms"
    finally:
        conn.close()
