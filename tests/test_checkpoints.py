import ormsgpack
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.serde.jsonplus import (
    EXT_CONSTRUCTOR_KW_ARGS,
    JsonPlusSerializer,
)
from langgraph.types import Command
from pydantic import BaseModel

from sentineldesk import config
from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB, ExecutionStatus


class _StubTool:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.calls: list[dict] = []

    def invoke(self, args):
        self.calls.append(dict(args))
        return self._reply


class _FakeLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def invoke(self, _messages):
        return self._responses.pop(0)


class _UntrustedModel(BaseModel):
    payload: str


_CONSTRUCT_COUNT = 0


class _UntrustedCallable:
    def __init__(self, payload: str) -> None:
        global _CONSTRUCT_COUNT
        _CONSTRUCT_COUNT += 1
        self.payload = payload


def test_thread_history_persists_across_restart(tmp_path, monkeypatch):
    checkpoints_path = tmp_path / "checkpoints.db"
    history_path = tmp_path / "history.db"
    thread = {"configurable": {"thread_id": "persist-history-thread"}}

    db1 = ActionHistoryDB(db_path=history_path)
    cp1, conn1 = graph_module.create_sqlite_checkpointer(checkpoints_path)
    try:
        monkeypatch.setattr(
            graph_module,
            "_build_llm",
            lambda: _FakeLLM([AIMessage(content="First reply persisted.")]),
        )
        app1 = graph_module.build_graph(history_db=db1, checkpointer=cp1)
        app1.invoke({"messages": [HumanMessage(content="Remember blue skies")]}, thread)
        assert conn1.execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"
    finally:
        conn1.close()

    # Reopen fresh checkpointer and graph pointing at the same SQLite file
    db2 = ActionHistoryDB(db_path=history_path)
    cp2, conn2 = graph_module.create_sqlite_checkpointer(checkpoints_path)
    try:
        monkeypatch.setattr(
            graph_module,
            "_build_llm",
            lambda: _FakeLLM([AIMessage(content="Second reply.")]),
        )
        app2 = graph_module.build_graph(history_db=db2, checkpointer=cp2)
        restored = app2.get_state(thread)
        msgs = restored.values.get("messages", [])
        assert len(msgs) == 2
        assert isinstance(msgs[0], HumanMessage)
        assert msgs[0].content == "Remember blue skies"
        assert isinstance(msgs[1], AIMessage)
        assert msgs[1].content == "First reply persisted."
    finally:
        conn2.close()


def test_pending_interrupt_survives_restart_and_resumes(tmp_path, monkeypatch):
    checkpoints_path = tmp_path / "checkpoints.db"
    history_path = tmp_path / "history.db"
    thread = {"configurable": {"thread_id": "persist-interrupt-thread"}}

    send_stub = _StubTool("Email sent successfully.")
    monkeypatch.setitem(graph_module.TOOL_MAP, "send_email", send_stub)

    db1 = ActionHistoryDB(db_path=history_path)
    cp1, conn1 = graph_module.create_sqlite_checkpointer(checkpoints_path)
    try:
        fake_llm_1 = _FakeLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "send_email",
                            "args": {
                                "recipient": "alice@example.com",
                                "subject": "Status Update",
                                "body": "All green.",
                            },
                            "id": "call-persist-send-1",
                        }
                    ],
                )
            ]
        )
        monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm_1)
        app1 = graph_module.build_graph(history_db=db1, checkpointer=cp1)
        app1.invoke({"messages": [HumanMessage(content="Send status email to Alice")]}, thread)

        paused_before = app1.get_state(thread)
        assert paused_before.next
        question_before = paused_before.tasks[0].interrupts[0].value["question"]
        assert "alice@example.com" in question_before
        assert send_stub.calls == []
    finally:
        conn1.close()

    # Simulate process restart on the same SQLite DB
    db2 = ActionHistoryDB(db_path=history_path)
    cp2, conn2 = graph_module.create_sqlite_checkpointer(checkpoints_path)
    try:
        fake_llm_2 = _FakeLLM([AIMessage(content="Sent the email to Alice.")])
        monkeypatch.setattr(graph_module, "_build_llm", lambda: fake_llm_2)
        app2 = graph_module.build_graph(history_db=db2, checkpointer=cp2)

        paused_after = app2.get_state(thread)
        assert paused_after.next
        question_after = paused_after.tasks[0].interrupts[0].value["question"]
        assert question_after == question_before

        result = app2.invoke(Command(resume="confirm"), thread)
        assert len(send_stub.calls) == 1
        assert result["messages"][-1].content == "Sent the email to Alice."
        rec = db2.get_execution("call-persist-send-1")
        assert rec is not None
        assert rec["status"] == ExecutionStatus.COMPLETED.value
        assert rec["approval_result"] == "approved"
    finally:
        conn2.close()


def test_strict_msgpack_blocks_untrusted_custom_type(tmp_path, monkeypatch):
    global _CONSTRUCT_COUNT
    _CONSTRUCT_COUNT = 0
    monkeypatch.setattr(config, "CHECKPOINT_STRICT_MSGPACK", True)

    cp, conn = graph_module.create_sqlite_checkpointer(tmp_path / "strict.db")
    try:
        # 1. Tampered Pydantic model dumped with a permissive serializer
        permissive = JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=True)
        model_blob = permissive.dumps_typed(_UntrustedModel(payload="evil"))
        assert isinstance(permissive.loads_typed(model_blob), _UntrustedModel)

        loaded_model = cp.serde.loads_typed(model_blob)
        assert not isinstance(loaded_model, _UntrustedModel)
        assert loaded_model == {"payload": "evil"}

        # 2. Tampered arbitrary Python callable constructor payload
        raw_ext = ormsgpack.packb(
            ormsgpack.Ext(
                EXT_CONSTRUCTOR_KW_ARGS,
                ormsgpack.packb((__name__, "_UntrustedCallable", {"payload": "boom"})),
            )
        )
        loaded_callable = cp.serde.loads_typed(("msgpack", raw_ext))
        assert _CONSTRUCT_COUNT == 0
        assert not isinstance(loaded_callable, _UntrustedCallable)
        assert loaded_callable == {"payload": "boom"}
    finally:
        conn.close()
