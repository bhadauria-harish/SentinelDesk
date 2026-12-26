import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from sentineldesk import config
from sentineldesk.brain import graph as graph_module
from sentineldesk.brain.fallback import ResilientToolRouter
from sentineldesk.history.db import ActionHistoryDB, ExecutionStatus
from sentineldesk.policy.permissions import PermissionLevel, evaluate_policy


class _ScriptedLLM:
    def __init__(self, items: list[AIMessage | Exception]) -> None:
        self._items = list(items)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_failover_triggers_on_groq_429_and_connection_error(monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_ENABLED", True)

    primary = _ScriptedLLM(
        [
            RuntimeError("Error code: 429 - rate_limit_exceeded"),
            httpx.ConnectError("Connection refused"),
        ]
    )
    fallback = _ScriptedLLM(
        [
            AIMessage(content="Handled locally #1"),
            AIMessage(content="Handled locally #2"),
        ]
    )
    router = ResilientToolRouter(
        primary,
        primary_label="groq/openai/gpt-oss-120b",
        fallback_factory=lambda: fallback,
        fallback_label="ollama/qwen2.5:7b",
        cooldown_seconds=0.0,
    )

    r1 = router.invoke([HumanMessage(content="hi")])
    assert r1.content == "Handled locally #1"
    assert router.last_active_model == "ollama/qwen2.5:7b"
    assert router.using_fallback is True

    r2 = router.invoke([HumanMessage(content="hi again")])
    assert r2.content == "Handled locally #2"
    assert router.last_active_model == "ollama/qwen2.5:7b"
    assert fallback.calls == 2


def test_cooldown_uses_fallback_until_expiry_then_probes_primary(monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_ENABLED", True)
    now = [100.0]

    primary = _ScriptedLLM(
        [
            RuntimeError("429 too many requests"),
            AIMessage(content="Primary recovered"),
        ]
    )
    fallback = _ScriptedLLM(
        [
            AIMessage(content="Fallback #1"),
            AIMessage(content="Fallback #2"),
        ]
    )
    router = ResilientToolRouter(
        primary,
        primary_label="groq/openai/gpt-oss-120b",
        fallback_factory=lambda: fallback,
        fallback_label="ollama/qwen2.5:7b",
        cooldown_seconds=60.0,
        clock=lambda: now[0],
    )

    # First call fails on primary and starts 60s cooldown
    assert router.invoke([HumanMessage(content="1")]).content == "Fallback #1"
    assert primary.calls == 1
    assert fallback.calls == 1

    # During cooldown, primary MUST NOT be called again
    now[0] = 130.0
    assert router.invoke([HumanMessage(content="2")]).content == "Fallback #2"
    assert primary.calls == 1
    assert fallback.calls == 2

    # After cooldown expires, primary is probed and succeeds
    now[0] = 161.0
    assert router.invoke([HumanMessage(content="3")]).content == "Primary recovered"
    assert primary.calls == 2
    assert router.last_active_model == "groq/openai/gpt-oss-120b"
    assert router.using_fallback is False


def test_fallback_disabled_does_not_call_ollama(monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_ENABLED", False)
    factory_called = False

    def _boom_factory():
        nonlocal factory_called
        factory_called = True
        raise AssertionError("Fallback factory must never be called when disabled!")

    primary = _ScriptedLLM([RuntimeError("429 rate limit")])
    router = ResilientToolRouter(
        primary,
        primary_label="groq/openai/gpt-oss-120b",
        fallback_factory=_boom_factory,
    )
    with pytest.raises(RuntimeError, match="429"):
        router.invoke([HumanMessage(content="hi")])
    assert not factory_called


def test_fallback_router_preserves_policy_and_interrupt_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_ENABLED", True)

    primary = _ScriptedLLM([RuntimeError("503 service unavailable")])
    fallback = _ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "fb-blocked-1", "name": "run_powershell", "args": {"cmd": "whoami"}},
                    {
                        "id": "fb-send-1",
                        "name": "send_email",
                        "args": {"recipient": "a@example.com", "subject": "Test", "body": "Hi"},
                    },
                ],
            ),
            AIMessage(content="Cancelled safely."),
        ]
    )
    router = ResilientToolRouter(
        primary,
        primary_label="groq/openai/gpt-oss-120b",
        fallback_factory=lambda: fallback,
        fallback_label="ollama/qwen2.5:7b",
        cooldown_seconds=60.0,
    )

    events: list[dict] = []
    db = ActionHistoryDB(db_path=tmp_path / "fallback_policy.db")
    monkeypatch.setattr(graph_module, "_build_llm", lambda _tools=None: router)

    app = graph_module.build_graph(history_db=db, on_event=events.append)
    thread = {"configurable": {"thread_id": "fb-policy-thread"}}

    app.invoke({"messages": [HumanMessage(content="do both")]}, thread)
    assert app.get_state(thread).next  # Paused on send_email interrupt()
    assert evaluate_policy("run_powershell", {}).level == PermissionLevel.BLOCKED
    assert db.get_execution("fb-blocked-1")["status"] == ExecutionStatus.FAILED.value
    assert db.get_execution("fb-blocked-1")["error_code"] == "DENIED"

    # Confirm cancellation leaves send_email cancelled
    app.invoke(Command(resume="cancel"), thread)
    assert db.get_execution("fb-send-1")["status"] == ExecutionStatus.CANCELLED.value
    assert any(
        ev.get("type") == "llm_model_used" and ev.get("model") == "ollama/qwen2.5:7b"
        for ev in events
    )
