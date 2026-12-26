from sentineldesk import config
from sentineldesk.main import parse_args
from sentineldesk.ui.state import UIState, UIStatusSnapshot
from sentineldesk.ui.tray import SystemTrayController, render_tray_icon
from sentineldesk.voice.state_machine import VoiceStateMachine


def test_icon_renderer_produces_valid_rgba_images_for_all_states():
    for state in UIState:
        img = render_tray_icon(state, size=64)
        assert img.size == (64, 64)
        assert img.mode == "RGBA"


def test_tray_callbacks_toggle_pause_dry_run_emergency_stop_and_quit(monkeypatch):
    monkeypatch.setattr(config, "GMAIL_DRY_RUN", True)
    pause_states: list[bool] = []
    stops = 0
    quits = 0

    def _on_stop():
        nonlocal stops
        stops += 1

    def _on_quit():
        nonlocal quits
        quits += 1

    controller = SystemTrayController(
        on_toggle_pause=pause_states.append,
        on_emergency_stop=_on_stop,
        on_quit=_on_quit,
    )

    # Toggle pause on -> off
    controller.handle_toggle_pause()
    controller.handle_toggle_pause()
    assert pause_states == [True, False]

    # Toggle Gmail dry-run off -> on
    controller.handle_toggle_dry_run()
    assert config.GMAIL_DRY_RUN is False
    controller.handle_toggle_dry_run()
    assert config.GMAIL_DRY_RUN is True

    # Trigger emergency stop and quit
    controller.handle_emergency_stop()
    assert stops == 1
    controller.handle_quit()
    assert quits == 1


def test_state_observer_notifies_ui_and_handles_listener_errors():
    vm = object.__new__(VoiceStateMachine)
    vm._on_status_change = None
    vm._status_observers = []

    seen: list[UIStatusSnapshot] = []

    def _broken_observer(_snap: UIStatusSnapshot) -> None:
        raise RuntimeError("UI widget exploded")

    vm.add_status_observer(_broken_observer)
    vm.add_status_observer(seen.append)

    # Broken observer must NOT crash VoiceStateMachine or block healthy observers
    vm._emit_status(UIState.CONFIRMING, "send_email")
    assert len(seen) == 1
    assert seen[0].state == UIState.CONFIRMING
    assert seen[0].detail == "send_email"


def test_cli_headless_flag_disables_tray_and_pill():
    default_args = parse_args([])
    assert not default_args.headless
    assert not default_args.no_tray
    assert not default_args.no_pill

    no_tray = parse_args(["--no-tray"])
    assert no_tray.no_tray and not no_tray.no_pill

    no_pill = parse_args(["--no-pill"])
    assert no_pill.no_pill and not no_pill.no_tray

    headless = parse_args(["--headless"])
    assert headless.headless
