import threading
from datetime import UTC, datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage

from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB
from sentineldesk.history.sessions import SessionManager
from sentineldesk.voice.session_commands import SessionCommand, parse_session_command
from sentineldesk.voice.state_machine import VoiceStateMachine


def test_session_manager_creates_persists_and_auto_titles_sanitized(tmp_path):
    db_path = tmp_path / "sessions.db"
    t0 = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)

    sm1 = SessionManager(db_path, new_on_startup=True)
    rec = sm1.create_session(now=t0)
    assert rec.title == "New session"
    assert rec.turn_count == 0

    updated = sm1.record_turn(
        rec.thread_id,
        "Check API with gsk_superSecret123 and Bearer my.jwt.tok please",
        domain="comms",
        now=t0 + timedelta(seconds=10),
    )
    assert updated.turn_count == 1
    assert updated.last_domain == "comms"
    assert "gsk_superSecret123" not in updated.title
    assert "my.jwt.tok" not in updated.title
    assert "[REDACTED_TOKEN]" in updated.title

    # Reopen fresh SessionManager against same SQLite DB
    sm2 = SessionManager(db_path, new_on_startup=False)
    loaded = sm2.get_session(rec.thread_id)
    assert loaded is not None
    assert loaded.title == updated.title
    assert loaded.turn_count == 1
    assert sm2.get_active_session().thread_id == rec.thread_id


def test_session_rotates_after_idle_timeout_but_holds_during_pending_interrupt(tmp_path):
    db_path = tmp_path / "rotate.db"
    t0 = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)

    sm = SessionManager(db_path, idle_timeout_minutes=15, new_on_startup=True)
    s1, rotated = sm.ensure_active_session(now=t0)
    assert rotated is True

    # Empty turn 0 session never rotates even after idle timeout
    same, rotated_empty = sm.ensure_active_session(now=t0 + timedelta(minutes=30))
    assert rotated_empty is False
    assert same.thread_id == s1.thread_id

    # After recording a turn, stays active within timeout
    sm.record_turn(s1.thread_id, "Check my unread emails", now=t0)
    same2, rotated_soon = sm.ensure_active_session(now=t0 + timedelta(minutes=14))
    assert rotated_soon is False
    assert same2.thread_id == s1.thread_id

    # Pending interrupt blocks auto-rotation even past timeout
    held, rotated_int = sm.ensure_active_session(
        now=t0 + timedelta(minutes=30),
        has_pending_interrupt=True,
    )
    assert rotated_int is False
    assert held.thread_id == s1.thread_id

    # Without pending interrupt, >= 15 minutes idle rotates to a fresh thread
    s2, rotated_idle = sm.ensure_active_session(
        now=t0 + timedelta(minutes=15),
        has_pending_interrupt=False,
    )
    assert rotated_idle is True
    assert s2.thread_id != s1.thread_id


def test_session_switch_supports_exact_id_ordinal_previous_and_fuzzy_title(tmp_path):
    db_path = tmp_path / "switch.db"
    t0 = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)

    sm = SessionManager(db_path, new_on_startup=True)
    s_gmail = sm.create_session(thread_id="sess_gmail", now=t0)
    sm.record_turn(s_gmail.thread_id, "Check unread Gmail from recruiter", now=t0)

    s_code = sm.create_session(thread_id="sess_code", now=t0 + timedelta(minutes=2))
    sm.record_turn(s_code.thread_id, "Review SentinelDesk safety policy", now=t0 + timedelta(minutes=2))

    # Exact thread_id
    hit, mtype, _ = sm.switch_session("sess_gmail", now=t0 + timedelta(minutes=3))
    assert mtype == "exact" and hit.thread_id == "sess_gmail"

    # Relative "previous" switches to the other recent session
    prev_hit, prev_type, _ = sm.switch_session("previous", now=t0 + timedelta(minutes=4))
    assert prev_type == "ordinal" and prev_hit.thread_id == "sess_code"

    # Ordinal "2" switches to second most recent
    ord_hit, ord_type, _ = sm.switch_session("2", now=t0 + timedelta(minutes=5))
    assert ord_type == "ordinal" and ord_hit.thread_id == "sess_gmail"

    # Fuzzy title match
    fuz_hit, fuz_type, _ = sm.switch_session("gmail", now=t0 + timedelta(minutes=6))
    assert fuz_type == "fuzzy" and fuz_hit.thread_id == "sess_gmail"

    # Ambiguous close titles return candidates instead of guessing
    s_a = sm.create_session(thread_id="sess_proj_a", now=t0 + timedelta(minutes=7))
    sm.record_turn(s_a.thread_id, "Weekly project report draft", now=t0 + timedelta(minutes=7))
    s_b = sm.create_session(thread_id="sess_proj_b", now=t0 + timedelta(minutes=8))
    sm.record_turn(s_b.thread_id, "Weekly project report review", now=t0 + timedelta(minutes=8))

    amb_hit, amb_type, amb_cands = sm.switch_session("weekly project report")
    assert amb_hit is None
    assert amb_type == "ambiguous"
    assert len(amb_cands) >= 2

    # Unknown query returns none
    miss_hit, miss_type, _ = sm.switch_session("zzzz_nonexistent_topic")
    assert miss_hit is None and miss_type == "none"


def test_parse_session_command_matches_session_phrases_and_ignores_app_commands():
    assert parse_session_command("new session") == SessionCommand("new")
    assert parse_session_command("Hey Jarvis, start a new session.") == SessionCommand("new")
    assert parse_session_command("start fresh") == SessionCommand("new")
    assert parse_session_command("list my sessions") == SessionCommand("list")
    assert parse_session_command("which session am I in?") == SessionCommand("current")
    assert parse_session_command("previous session") == SessionCommand("switch", "previous")
    assert parse_session_command("switch to the Gmail session") == SessionCommand("switch", "gmail")
    assert parse_session_command("go back to my coding session") == SessionCommand("switch", "coding")
    assert parse_session_command("resume session 2") == SessionCommand("switch", "2")

    # Non-session commands MUST return None (no hijacking!)
    for normal in (
        "switch to Chrome",
        "open VS Code",
        "open a new tab",
        "list files",
        "go back",
        "resume music",
    ):
        assert parse_session_command(normal) is None, f"Incorrectly hijacked: {normal!r}"


def test_sqlite_checkpoints_isolate_separate_session_threads(tmp_path, monkeypatch):
    sm = SessionManager(tmp_path / "hist.db", new_on_startup=True)
    sa = sm.create_session(thread_id="thread_alpha")
    sb = sm.create_session(thread_id="thread_beta")

    db = ActionHistoryDB(db_path=tmp_path / "hist.db")
    cp, conn = graph_module.create_sqlite_checkpointer(tmp_path / "checkpoints.db")
    try:
        replies = iter(
            [
                AIMessage(content="Alpha remembered."),
                AIMessage(content="Beta remembered."),
            ]
        )

        class _SeqLLM:
            def invoke(self, _messages):
                return next(replies)

        monkeypatch.setattr(graph_module, "_build_llm", lambda _tools=None: _SeqLLM())
        app = graph_module.build_graph(history_db=db, checkpointer=cp)

        cfg_a = {"configurable": {"thread_id": sa.thread_id}}
        cfg_b = {"configurable": {"thread_id": sb.thread_id}}
        app.invoke({"messages": [HumanMessage(content="Alpha note")]}, cfg_a)
        app.invoke({"messages": [HumanMessage(content="Beta note")]}, cfg_b)

        msgs_a = [m.content for m in app.get_state(cfg_a).values["messages"]]
        msgs_b = [m.content for m in app.get_state(cfg_b).values["messages"]]
        assert msgs_a == ["Alpha note", "Alpha remembered."]
        assert msgs_b == ["Beta note", "Beta remembered."]
    finally:
        conn.close()


def test_voice_state_machine_handles_session_commands_with_zero_llm_calls(tmp_path):
    sm = SessionManager(tmp_path / "vm_sessions.db", new_on_startup=True)
    s1 = sm.create_session(thread_id="sess_first")
    sm.record_turn(s1.thread_id, "Check unread Gmail")

    llm_calls: list[str] = []
    cancelled_pending = 0
    seen_spoken: list[str] = []
    active_ids: list[str] = []

    def _on_cancel():
        nonlocal cancelled_pending
        cancelled_pending += 1

    class _FakeAudioIO:
        def speak(self, text: str, *, barge_in_event=None) -> float:
            seen_spoken.append(text)
            return 0.05

    vm = object.__new__(VoiceStateMachine)
    vm.on_command = lambda t: (llm_calls.append(t), "LLM reply")[1]
    vm.on_session_end = None
    vm.on_turn_metrics = None
    vm._on_status_change = None
    vm._status_observers = []
    vm._is_confirmation_fn = lambda: True
    vm.session_manager = sm
    vm._on_cancel_pending = _on_cancel
    vm._on_thread_change = lambda rec: active_ids.append(rec.thread_id)
    vm.pause_event = threading.Event()
    vm.shutdown_event = threading.Event()
    vm.audio_io = _FakeAudioIO()

    vm._handle_command("new session", 0.1)
    new_tid = sm.get_active_session().thread_id
    assert new_tid != "sess_first"
    assert cancelled_pending == 1
    assert llm_calls == []

    vm._handle_command("list sessions", 0.1)
    assert "Gmail" in seen_spoken[-1]
    assert llm_calls == []

    vm._handle_command("switch to Gmail session", 0.1)
    assert sm.get_active_session().thread_id == "sess_first"
    assert cancelled_pending == 2
    assert active_ids[-1] == "sess_first"
    assert llm_calls == []
