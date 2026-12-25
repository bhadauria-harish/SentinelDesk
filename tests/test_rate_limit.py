from langchain_core.messages import AIMessage, HumanMessage

from sentineldesk import config
from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB


class _RateLimitError(Exception):
    def __init__(self, message: str = "429 Too Many Requests", retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = 429
        self.response = (
            type("Resp", (), {"headers": {"retry-after": retry_after}})()
            if retry_after is not None
            else None
        )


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


def test_transient_429_retries_and_succeeds(tmp_path, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(graph_module.time, "sleep", sleeps.append)
    monkeypatch.setattr(config, "ROUTER_MAX_RETRIES", 2)
    monkeypatch.setattr(config, "ROUTER_RETRY_MAX_WAIT_S", 5.0)

    fake_llm = _ScriptedLLM(
        [
            _RateLimitError(retry_after="1.5"),
            AIMessage(content="All set."),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "rl1.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="Hello")]},
        {"configurable": {"thread_id": "rl-retry-ok"}},
    )

    assert res["messages"][-1].content == "All set."
    assert fake_llm.calls == 2
    assert sleeps == [1.5]


def test_exhausted_429_returns_spoken_fallback_and_caps_wait(tmp_path, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(graph_module.time, "sleep", sleeps.append)
    monkeypatch.setattr(config, "ROUTER_MAX_RETRIES", 2)
    monkeypatch.setattr(config, "ROUTER_RETRY_MAX_WAIT_S", 4.0)

    fake_llm = _ScriptedLLM(
        [
            _RateLimitError(retry_after="99"),
            _RateLimitError(retry_after="bad-value"),
            _RateLimitError(),
        ]
    )
    monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm)

    app = graph_module.build_graph(history_db=ActionHistoryDB(db_path=tmp_path / "rl2.db"))
    res = app.invoke(
        {"messages": [HumanMessage(content="Open Calculator")]},
        {"configurable": {"thread_id": "rl-exhausted"}},
    )

    assert "rate limit" in res["messages"][-1].content.lower()
    assert fake_llm.calls == 3
    # First wait capped at 4.0; second falls back to exponential backoff (2**1 = 2.0)
    assert sleeps == [4.0, 2.0]