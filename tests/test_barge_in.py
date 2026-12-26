import threading

import numpy as np
import sounddevice as sd

from sentineldesk import config
from sentineldesk.safety import emergency_stop
from sentineldesk.voice import audio_io as audio_io_module
from sentineldesk.voice import barge_in as barge_in_module
from sentineldesk.voice import state_machine as sm_module
from sentineldesk.voice.audio_io import AudioIO
from sentineldesk.voice.barge_in import BargeInMonitor, classify_barge_in_phrase
from sentineldesk.voice.state_machine import VoiceStateMachine


class _FakePredictor:
    def __init__(self, scores: list[float]) -> None:
        self._scores = list(scores)
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(self, _frame):
        val = self._scores.pop(0) if self._scores else 0.0
        return {"hey_jarvis": val}


class _FakeDucker:
    def __init__(self) -> None:
        self.ducks = 0
        self.restores = 0

    def __enter__(self):
        self.ducks += 1
        return self

    def __exit__(self, *_args):
        self.restores += 1

    def restore(self):
        self.restores += 1


class _FakeWakeListener:
    def __init__(self) -> None:
        self._model = _FakePredictor([])
        self._model_key = "hey_jarvis"

    def wait_for_wake_word(self) -> float:
        return 0.9


def _make_vm(on_command, *, is_confirm_fn=None, captures=None) -> VoiceStateMachine:
    vm = object.__new__(VoiceStateMachine)
    vm.on_command = on_command
    vm.on_session_end = None
    vm.on_turn_metrics = None
    vm._on_status_change = None
    vm._status_observers = []
    vm._is_confirmation_fn = is_confirm_fn
    vm.pause_event = threading.Event()
    vm.shutdown_event = threading.Event()
    vm.wake_listener = _FakeWakeListener()
    vm.ducker = _FakeDucker()
    cap_queue = list(captures or [])
    vm._capture_and_transcribe = lambda _t: cap_queue.pop(0) if cap_queue else (None, 0.0)
    return vm


def test_classify_barge_in_phrase_handles_stop_listen_and_commands():
    for stop_phrase in ("stop", "Jarvis, stop", "hey jarvis be quiet", "cancel", "nevermind"):
        action, text = classify_barge_in_phrase(stop_phrase)
        assert action == "stop", f"Expected stop for {stop_phrase!r}, got {(action, text)}"
        assert text == ""

    assert classify_barge_in_phrase("listen") == ("listen", "")
    assert classify_barge_in_phrase("jarvis listen") == ("listen", "")
    assert classify_barge_in_phrase("jarvis scroll down") == ("command", "scroll down")
    assert classify_barge_in_phrase("Hey Jarvis, open Chrome") == ("command", "open Chrome")


def test_barge_in_monitor_ignores_cooldown_and_triggers_above_threshold():
    predictor = _FakePredictor([0.99, 0.92])
    triggers = 0
    now = [10.0]

    def _on_trigger():
        nonlocal triggers
        triggers += 1

    monitor = BargeInMonitor(
        predictor,
        threshold=0.75,
        cooldown_s=0.4,
        on_trigger=_on_trigger,
        model_key="hey_jarvis",
        clock=lambda: now[0],
    )
    monitor._reset_predictor()
    monitor._start_time = 10.0
    frame = np.zeros(1280, dtype=np.int16)

    # Inside cooldown window (0.1s < 0.4s): high score must be ignored
    now[0] = 10.1
    assert monitor.process_frame(frame) is False
    assert not monitor.barge_in_event.is_set()
    assert triggers == 0

    # After cooldown (0.5s >= 0.4s): triggers once
    now[0] = 10.5
    assert monitor.process_frame(frame) is True
    assert monitor.barge_in_event.is_set()
    assert triggers == 1
    assert predictor.reset_calls == 1


def test_barge_in_monitor_degrades_gracefully_on_input_stream_error(monkeypatch):
    def _boom_query(_device, _kind):
        raise sd.PortAudioError("Exclusive audio device busy")

    monkeypatch.setattr(barge_in_module.sd, "query_devices", _boom_query)
    predictor = _FakePredictor([0.9])
    monitor = BargeInMonitor(
        predictor,
        device_resolver=lambda: None,
    )
    assert monitor.start() is False
    assert monitor.degraded is True
    monitor.stop()  # Safe idempotent cleanup


def test_speak_pipelined_aborts_immediately_on_barge_in_without_emergency_stop(monkeypatch):
    io = object.__new__(AudioIO)
    barge_event = threading.Event()
    played: list[float] = []
    stop_calls = 0

    def _fake_sd_stop():
        nonlocal stop_calls
        stop_calls += 1

    monkeypatch.setattr(audio_io_module.sd, "stop", _fake_sd_stop)

    def _fake_synth(chunk: str) -> tuple[np.ndarray, int]:
        tag = 1.0 if chunk.startswith("First") else (2.0 if chunk.startswith("Second") else 3.0)
        return np.full(8, tag, dtype=np.float32), 24000

    def _fake_play(audio: np.ndarray, _sr: int) -> None:
        played.append(float(audio[0]))
        barge_event.set()

    text = (
        "First sentence is long enough for chunk one. "
        "Second sentence is long enough for chunk two. "
        "Third sentence is long enough for chunk three."
    )
    io.speak_pipelined(
        text,
        barge_in_event=barge_event,
        synth_fn=_fake_synth,
        play_fn=_fake_play,
    )

    assert played == [1.0]
    assert stop_calls >= 1
    assert not emergency_stop.is_stop_requested()


def test_state_machine_barge_in_stop_phrase_returns_idle_with_zero_llm_calls(monkeypatch):
    monkeypatch.setattr(config, "BARGE_IN_ENABLED", True)
    commands: list[str] = []

    class _BargingMonitor:
        def __init__(self, _pred, *, barge_in_event, **_kw):
            self._ev = barge_in_event

        def __enter__(self):
            self._ev.set()
            return self

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(sm_module, "BargeInMonitor", _BargingMonitor)

    class _FakeAudioIO:
        def speak(self, _text: str, *, barge_in_event=None) -> float:
            return 0.1

    vm = _make_vm(
        lambda text: (commands.append(text), "Long response here.")[1],
        captures=[("jarvis stop", 0.2)],
    )
    vm.audio_io = _FakeAudioIO()
    vm._handle_command("tell me a story", 0.3)

    assert commands == ["tell me a story"]


def test_state_machine_barge_in_new_command_runs_followup_and_ducks_once(monkeypatch):
    monkeypatch.setattr(config, "BARGE_IN_ENABLED", True)
    commands: list[str] = []
    barge_fired = [False]

    class _OnceMonitor:
        def __init__(self, _pred, *, barge_in_event, **_kw):
            self._ev = barge_in_event

        def __enter__(self):
            if not barge_fired[0]:
                barge_fired[0] = True
                self._ev.set()
            return self

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(sm_module, "BargeInMonitor", _OnceMonitor)

    class _FakeAudioIO:
        def play_wav(self, _path):
            pass

        def speak(self, _text: str, *, barge_in_event=None) -> float:
            return 0.1

    vm = _make_vm(
        lambda text: (commands.append(text), f"Handled {text}.")[1],
        captures=[
            ("tell me news", 0.2),      # Primary command
            ("scroll down", 0.2),       # Barge-in command
            (None, 0.0),                # End follow-up loop
        ],
    )
    vm.audio_io = _FakeAudioIO()
    vm.run_once()

    assert commands == ["tell me news", "scroll down"]
    assert vm.ducker.ducks == 1
    assert vm.ducker.restores == 1


def test_state_machine_barge_in_during_confirmation_cancels_pending_interrupt(monkeypatch):
    monkeypatch.setattr(config, "BARGE_IN_ENABLED", True)
    commands: list[str] = []
    confirm_state = [False]

    class _ConfirmMonitor:
        def __init__(self, _pred, *, barge_in_event, **_kw):
            self._ev = barge_in_event

        def __enter__(self):
            if confirm_state[0]:
                self._ev.set()
            return self

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(sm_module, "BargeInMonitor", _ConfirmMonitor)

    class _FakeAudioIO:
        def speak(self, _text: str, *, barge_in_event=None) -> float:
            return 0.1

    def _on_cmd(text: str) -> str:
        commands.append(text)
        if text == "send email":
            confirm_state[0] = True
            return "Confirm sending email to alice@example.com? Say confirm or cancel."
        confirm_state[0] = False
        return "Cancelled."

    vm = _make_vm(
        _on_cmd,
        is_confirm_fn=lambda: confirm_state[0],
        captures=[("stop", 0.1)],
    )
    vm.audio_io = _FakeAudioIO()
    vm._handle_command("send email", 0.2)

    assert commands == ["send email", "cancel"]
    assert confirm_state[0] is False


def test_state_machine_barge_in_respects_max_consecutive_cap(monkeypatch):
    monkeypatch.setattr(config, "BARGE_IN_ENABLED", True)
    monkeypatch.setattr(config, "BARGE_IN_MAX_CONSECUTIVE", 2)
    commands: list[str] = []

    class _AlwaysBargeMonitor:
        def __init__(self, _pred, *, barge_in_event, **_kw):
            self._ev = barge_in_event

        def __enter__(self):
            self._ev.set()
            return self

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(sm_module, "BargeInMonitor", _AlwaysBargeMonitor)

    class _FakeAudioIO:
        def speak(self, _text: str, *, barge_in_event=None) -> float:
            return 0.1

    vm = _make_vm(
        lambda text: (commands.append(text), "Okay.")[1],
        captures=[("next one", 0.1)] * 10,
    )
    vm.audio_io = _FakeAudioIO()
    vm._handle_command("start", 0.1)

    # Initial turn (depth 0) + 2 chained barge-ins (depth 1, depth 2 -> barge disabled)
    assert len(commands) == 3
