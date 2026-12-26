import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from datetime import UTC, datetime

from PySide6.QtCore import QEvent, QPointF
from PySide6.QtGui import QEnterEvent
from PySide6.QtWidgets import QApplication

from sentineldesk.history.sessions import SessionManager, SessionRecord
from sentineldesk.main import parse_args
from sentineldesk.ui.dynamic_island import DynamicIslandWindow
from sentineldesk.ui.island_model import (
    MODE_SPECS,
    IslandMode,
    compute_centered_geometry,
    get_layout_spec,
)
from sentineldesk.ui.state import UIState, UIStatusSnapshot
from sentineldesk.voice.state_machine import VoiceStateMachine


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_island_model_resolves_modes_and_centered_top_geometry():
    idle = UIStatusSnapshot(state=UIState.IDLE)
    assert get_layout_spec(idle).mode == IslandMode.COMPACT
    assert get_layout_spec(idle).width == 128
    assert get_layout_spec(idle).height == 24
    assert get_layout_spec(idle).corner_radius == 12

    assert get_layout_spec(idle, hovered=True).mode == IslandMode.HOVER_ACTIONS
    assert get_layout_spec(idle, hovered=True).width == 236
    assert get_layout_spec(idle, hovered=True).height == 30
    assert get_layout_spec(idle, hovered=True).corner_radius == 15

    assert get_layout_spec(idle, drawer_open=True).mode == IslandMode.SESSIONS_DRAWER
    assert get_layout_spec(idle, drawer_open=True).width == 280
    assert get_layout_spec(idle, drawer_open=True).height == 186
    assert get_layout_spec(idle, drawer_open=True).corner_radius == 18

    listening = UIStatusSnapshot(state=UIState.LISTENING)
    assert get_layout_spec(listening).mode == IslandMode.LISTENING
    assert get_layout_spec(listening).width == 210
    assert get_layout_spec(listening).height == 32
    assert get_layout_spec(listening).corner_radius == 16

    acting = UIStatusSnapshot(state=UIState.ACTING, specialist="dev", detail="Reading db.py")
    assert get_layout_spec(acting).mode == IslandMode.ACTING
    assert get_layout_spec(acting).width == 256
    assert get_layout_spec(acting).height == 34
    assert get_layout_spec(acting).corner_radius == 17

    speaking = UIStatusSnapshot(state=UIState.ACTING, specialist="web", speaking=True)
    assert get_layout_spec(speaking).mode == IslandMode.SPEAKING
    assert get_layout_spec(speaking).width == 256
    assert get_layout_spec(speaking).height == 34
    assert get_layout_spec(speaking).corner_radius == 17
    assert get_layout_spec(speaking).accent_color == "#06B6D4"

    confirming = UIStatusSnapshot(state=UIState.CONFIRMING, confirmation_prompt="Send email?")
    assert get_layout_spec(confirming, drawer_open=True).mode == IslandMode.CONFIRMING
    assert get_layout_spec(confirming).width == 320
    assert get_layout_spec(confirming).height == 84
    assert get_layout_spec(confirming).corner_radius == 18

    paused = UIStatusSnapshot(state=UIState.PAUSED)
    assert get_layout_spec(paused).mode == IslandMode.PAUSED
    assert get_layout_spec(paused).width == 164
    assert get_layout_spec(paused).height == 28
    assert get_layout_spec(paused).corner_radius == 14

    stopped = UIStatusSnapshot(state=UIState.STOPPED)
    assert get_layout_spec(stopped).mode == IslandMode.STOPPED
    assert get_layout_spec(stopped).width == 164
    assert get_layout_spec(stopped).height == 28
    assert get_layout_spec(stopped).corner_radius == 14

    # Centered horizontally at top of a 1920x1080 primary screen
    for spec in MODE_SPECS.values():
        x, y, w, h = compute_centered_geometry(0, 0, 1920, 6, spec.width, spec.height)
        assert w == spec.width
        assert h == spec.height
        assert y == 6
        assert x + w // 2 == 960


def test_dynamic_island_widget_renders_and_morphs_offscreen():
    app = _ensure_qapp()
    window = DynamicIslandWindow(animation_ms=0)
    try:
        window.show()
        app.processEvents()

        # IDLE -> timer stopped
        window.apply_snapshot(UIStatusSnapshot(state=UIState.IDLE))
        app.processEvents()
        assert window.mode == IslandMode.COMPACT
        assert not window.waveform_timer_active
        assert window.compact_label.text() == "SentinelDesk"

        # Hover expands IDLE -> HOVER_ACTIONS
        enter_ev = QEnterEvent(QPointF(10, 10), QPointF(10, 10), QPointF(10, 10))
        window.enterEvent(enter_ev)
        app.processEvents()
        assert window.mode == IslandMode.HOVER_ACTIONS
        assert not window.waveform_timer_active
        window.leaveEvent(QEvent(QEvent.Type.Leave))
        app.processEvents()
        assert window.mode == IslandMode.COMPACT

        # LISTENING -> waveform timer active (<= 20 FPS -> interval >= 50ms)
        window.apply_snapshot(UIStatusSnapshot(state=UIState.LISTENING, detail="Listening..."))
        window.apply_audio_level(0.7)
        app.processEvents()
        assert window.mode == IslandMode.LISTENING
        assert window.waveform_timer_active
        assert window.listen_wave.interval_ms >= 50

        # ACTING with specialist badge
        window.apply_snapshot(
            UIStatusSnapshot(state=UIState.ACTING, specialist="dev", detail="Running task")
        )
        app.processEvents()
        assert window.mode == IslandMode.ACTING
        assert window.specialist_badge.text() == "DEV"
        assert not window.specialist_badge.isHidden()
        assert window.waveform_timer_active

        # CONFIRMING -> timer stopped, prompt and buttons enabled
        window.apply_snapshot(
            UIStatusSnapshot(
                state=UIState.CONFIRMING,
                confirmation_prompt="Send email to rahul@example.com?",
            )
        )
        app.processEvents()
        assert window.mode == IslandMode.CONFIRMING
        assert not window.waveform_timer_active
        assert "rahul@example.com" in window.confirm_prompt_label.text()
        assert window.confirm_btn.isEnabled()
        assert window.cancel_btn.isEnabled()

        # PAUSED -> timer stopped
        window.apply_snapshot(UIStatusSnapshot(state=UIState.PAUSED))
        app.processEvents()
        assert window.mode == IslandMode.PAUSED
        assert not window.waveform_timer_active
    finally:
        window.close()
        app.processEvents()


def test_dynamic_island_buttons_invoke_stop_listen_confirm_cancel_and_session_callbacks():
    app = _ensure_qapp()
    events: list[tuple[str, str]] = []
    now = datetime.now(UTC).isoformat()
    sample_sessions = [
        SessionRecord(
            thread_id="sess_1",
            title="GitHub PR Review",
            created_at=now,
            last_active_at=now,
            turn_count=3,
            last_domain="dev",
        ),
        SessionRecord(
            thread_id="sess_2",
            title="Inbox Summary",
            created_at=now,
            last_active_at=now,
            turn_count=1,
            last_domain="comms",
        ),
    ]

    window = DynamicIslandWindow(
        on_listen=lambda: events.append(("listen", "")),
        on_stop=lambda: events.append(("stop", "")),
        on_toggle_pause=lambda p: events.append(("pause", str(p))),
        on_confirm=lambda: events.append(("confirm", "")),
        on_cancel=lambda: events.append(("cancel", "")),
        on_new_session=lambda: events.append(("new_session", "")),
        on_select_session=lambda tid: events.append(("select_session", tid)),
        list_sessions_fn=lambda: sample_sessions,
        animation_ms=0,
    )
    try:
        window.show()
        window.apply_snapshot(UIStatusSnapshot(state=UIState.IDLE, session_id="sess_1"))
        app.processEvents()

        # Listen button
        window.listen_btn.click()
        assert ("listen", "") in events

        # Stop button (during LISTENING and ACTING)
        window.stop_listen_btn.click()
        window.stop_acting_btn.click()
        assert events.count(("stop", "")) == 2

        # Confirm locks out duplicate clicks immediately
        window.apply_snapshot(
            UIStatusSnapshot(state=UIState.CONFIRMING, confirmation_prompt="Send draft?")
        )
        app.processEvents()
        window.confirm_btn.click()
        window.confirm_btn.click()
        window.cancel_btn.click()
        assert events.count(("confirm", "")) == 1
        assert events.count(("cancel", "")) == 0
        assert not window.confirm_btn.isEnabled()
        assert not window.cancel_btn.isEnabled()

        # New prompt re-enables buttons and allows Cancel once
        window.apply_snapshot(
            UIStatusSnapshot(state=UIState.CONFIRMING, confirmation_prompt="Install 7zip?")
        )
        app.processEvents()
        assert window.confirm_btn.isEnabled()
        assert window.cancel_btn.isEnabled()
        window.cancel_btn.click()
        window.confirm_btn.click()
        assert events.count(("cancel", "")) == 1
        assert events.count(("confirm", "")) == 1

        # Sessions drawer: + New and session row click
        window.apply_snapshot(UIStatusSnapshot(state=UIState.IDLE, session_id="sess_1"))
        window.sessions_btn.click()
        app.processEvents()
        assert window.mode == IslandMode.SESSIONS_DRAWER
        assert len(window.session_row_buttons) == 2

        window.drawer_new_btn.click()
        assert events.count(("new_session", "")) == 1

        window.sessions_btn.click()
        app.processEvents()
        window.session_row_buttons[1].click()
        assert ("select_session", "sess_2") in events
    finally:
        window.close()
        app.processEvents()


def test_voice_state_machine_accepts_ui_confirmation_and_session_switch_safely(tmp_path):
    sm = SessionManager(tmp_path / "sessions.db", new_on_startup=True)
    s1 = sm.create_session("First Task", thread_id="sess_first")
    s2 = sm.create_session("Second Task", thread_id="sess_second")
    active_threads: list[str] = []
    cancelled_pending = 0

    def _on_cancel() -> None:
        nonlocal cancelled_pending
        cancelled_pending += 1

    vm = object.__new__(VoiceStateMachine)
    vm._on_status_change = None
    vm._status_observers = []
    vm.session_manager = sm
    vm._on_cancel_pending = _on_cancel
    vm._on_thread_change = lambda rec: active_threads.append(rec.thread_id)
    vm._ensure_ui_hooks()

    # Rejects invalid or unopened confirmation clicks
    assert not vm.submit_ui_confirmation("confirm")
    vm.begin_confirmation_wait()
    assert not vm.submit_ui_confirmation("maybe")

    # Cancel wins once; duplicate Confirm is rejected
    assert vm.submit_ui_confirmation("cancel")
    assert not vm.submit_ui_confirmation("confirm")
    assert vm.consume_ui_confirmation() == "cancel"

    # Confirm resumes once on next prompt
    vm.begin_confirmation_wait()
    assert vm.submit_ui_confirmation("confirm")
    assert not vm.submit_ui_confirmation("cancel")
    assert vm.consume_ui_confirmation() == "confirm"

    # Switching sessions cancels pending interrupt BEFORE changing thread_id
    vm.begin_confirmation_wait()
    switched = vm.switch_session_from_ui(s1.thread_id)
    assert switched is not None
    assert switched.thread_id == s1.thread_id
    assert cancelled_pending == 1
    assert active_threads == [s1.thread_id]
    assert vm.consume_ui_confirmation() == "cancel"

    # Starting a new session from UI also cancels pending interrupt
    vm.begin_confirmation_wait()
    created = vm.start_new_session_from_ui()
    assert created is not None
    assert created.thread_id not in {s1.thread_id, s2.thread_id}
    assert cancelled_pending == 2
    assert active_threads[-1] == created.thread_id


def test_cli_no_island_and_headless_flags_disable_island():
    defaults = parse_args([])
    assert not defaults.no_island
    assert not defaults.headless
    assert not defaults.no_tray
    assert not defaults.no_pill

    no_island = parse_args(["--no-island"])
    assert no_island.no_island
    assert not no_island.headless
    assert not no_island.no_pill

    headless = parse_args(["--headless"])
    assert headless.headless
