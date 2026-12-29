import contextlib
import threading
import time
from collections.abc import Callable
from enum import Enum, auto
from typing import Any

import sounddevice as sd

from sentineldesk import config
from sentineldesk.safety.emergency_stop import is_stop_requested, request_stop
from sentineldesk.ui.state import UIState, UIStatusSnapshot
from sentineldesk.voice.audio_io import AudioIO
from sentineldesk.voice.barge_in import BargeInMonitor, classify_barge_in_phrase
from sentineldesk.voice.ducking import AudioDucker
from sentineldesk.voice.session_commands import parse_session_command
from sentineldesk.voice.speech_formatter import format_for_speech
from sentineldesk.voice.wake_word import WakeWordListener


class VoiceState(Enum):
    SLEEP = auto()
    GREET = auto()
    LISTEN_PRIMARY = auto()
    NUDGE = auto()
    LISTEN_FINAL = auto()
    FOLLOWUP = auto()


class VoiceStateMachine:
    """Runs the always-on voice loop and passes transcribed commands to `on_command`."""

    def __init__(
        self,
        on_command: Callable[[str], str],
        on_session_end: Callable[[], None] | None = None,
        on_turn_metrics: Callable[[dict[str, Any]], None] | None = None,
        on_status_change: Callable[[UIState, str], None] | None = None,
        is_confirmation_fn: Callable[[], bool] | None = None,
        session_manager: Any | None = None,
        on_cancel_pending: Callable[[], None] | None = None,
        on_thread_change: Callable[[Any], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
        on_emergency_stop: Callable[[], None] | None = None,
        on_speaking_change: Callable[[bool], None] | None = None,
        pause_event: threading.Event | None = None,
        shutdown_event: threading.Event | None = None,
    ) -> None:
        self.on_command = on_command
        self.on_session_end = on_session_end
        self.on_turn_metrics = on_turn_metrics
        self._status_observers: list[Callable[[UIStatusSnapshot], None]] = []
        self._on_status_change = on_status_change
        self._is_confirmation_fn = is_confirmation_fn
        self.session_manager = session_manager
        self._on_cancel_pending = on_cancel_pending
        self._on_thread_change = on_thread_change
        self._on_audio_level = on_audio_level
        self._on_emergency_stop = on_emergency_stop
        self._on_speaking_change = on_speaking_change
        self.pause_event = pause_event or threading.Event()
        self.shutdown_event = shutdown_event or threading.Event()
        self._wake_cancel_event = threading.Event()
        self._manual_listen_event = threading.Event()
        self._end_session_event = threading.Event()
        self._state_lock = threading.Lock()
        self._speaking = False
        self._active_barge_in_event: threading.Event | None = None
        self._ui_confirm_lock = threading.Lock()
        self._awaiting_confirmation = False
        self._ui_confirm_value: str | None = None
        self._ui_confirm_event = threading.Event()
        self._last_level_emit = 0.0
        self.wake_listener = WakeWordListener()
        self.audio_io = AudioIO()
        self.ducker = AudioDucker()

    def add_status_observer(self, observer: Callable[[UIStatusSnapshot], None]) -> None:
        if observer not in self._status_observers:
            self._status_observers.append(observer)

    def _ensure_ui_hooks(self) -> None:
        """Lazily initializes lock/event fields for tests using object.__new__."""
        if not hasattr(self, "_state_lock"):
            self._state_lock = threading.Lock()
        if not hasattr(self, "_ui_confirm_lock"):
            self._ui_confirm_lock = threading.Lock()
        if not hasattr(self, "_wake_cancel_event"):
            self._wake_cancel_event = threading.Event()
        if not hasattr(self, "_manual_listen_event"):
            self._manual_listen_event = threading.Event()
        if not hasattr(self, "_end_session_event"):
            self._end_session_event = threading.Event()
        if not hasattr(self, "_ui_confirm_event"):
            self._ui_confirm_event = threading.Event()
        if not hasattr(self, "_speaking"):
            self._speaking = False
        if not hasattr(self, "_active_barge_in_event"):
            self._active_barge_in_event = None
        if not hasattr(self, "_awaiting_confirmation"):
            self._awaiting_confirmation = False
        if not hasattr(self, "_ui_confirm_value"):
            self._ui_confirm_value = None
        if not hasattr(self, "_last_level_emit"):
            self._last_level_emit = 0.0

    def trigger_manual_listen(self) -> None:
        """Wakes the voice loop directly into LISTENING on a one-tap UI click."""
        self._ensure_ui_hooks()
        self.pause_event.clear()
        self._manual_listen_event.set()
        self._wake_cancel_event.set()

    def trigger_ui_stop(self) -> str:
        """Stops active TTS or planning immediately and ends the session so audio restores."""
        self._ensure_ui_hooks()
        self._end_session_event.set()
        with self._state_lock:
            speaking = self._speaking
            active_event = self._active_barge_in_event
        if speaking:
            if active_event is not None:
                active_event.set()
            with contextlib.suppress(Exception):
                sd.stop()
            ducker = getattr(self, "ducker", None)
            if ducker is not None:
                with contextlib.suppress(Exception):
                    ducker.restore()
            return "barge_in"

        with self._ui_confirm_lock:
            if self._awaiting_confirmation and self._ui_confirm_value is None:
                self._ui_confirm_value = "cancel"
                self._ui_confirm_event.set()
        on_stop = getattr(self, "_on_emergency_stop", None)
        if on_stop is not None:
            on_stop()
        else:
            request_stop()
        self._wake_cancel_event.set()
        with contextlib.suppress(Exception):
            sd.stop()
        ducker = getattr(self, "ducker", None)
        if ducker is not None:
            with contextlib.suppress(Exception):
                ducker.restore()
        return "emergency_stop"

    def begin_confirmation_wait(self) -> None:
        """Marks the state machine ready to accept a single UI Confirm/Cancel click."""
        self._ensure_ui_hooks()
        with self._ui_confirm_lock:
            self._ui_confirm_value = None
            self._ui_confirm_event.clear()
            self._awaiting_confirmation = True

    def consume_ui_confirmation(self) -> str | None:
        """Atomically consumes the pending UI confirmation decision and closes the gate."""
        self._ensure_ui_hooks()
        with self._ui_confirm_lock:
            val = self._ui_confirm_value
            self._ui_confirm_value = None
            self._awaiting_confirmation = False
            self._ui_confirm_event.clear()
            return val

    def submit_ui_confirmation(self, decision: str) -> bool:
        """
        Thread-safely submits 'confirm' or 'cancel' while awaiting an interrupt() reply.
        First valid response wins; returns False if invalid or no confirmation is open.
        """
        self._ensure_ui_hooks()
        normalized = str(decision or "").strip().lower()
        if normalized not in {"confirm", "cancel"}:
            return False
        with self._ui_confirm_lock:
            if not self._awaiting_confirmation or self._ui_confirm_value is not None:
                return False
            self._ui_confirm_value = normalized
            self._ui_confirm_event.set()
        with self._state_lock:
            active_event = self._active_barge_in_event
        if active_event is not None:
            active_event.set()
        with contextlib.suppress(Exception):
            sd.stop()
        return True

    def switch_session_from_ui(self, thread_id: str) -> Any | None:
        """Cancels any pending interrupt before switching SQLite sessions from the UI."""
        self._ensure_ui_hooks()
        sm = getattr(self, "session_manager", None)
        if sm is None or not str(thread_id or "").strip():
            return None
        self.submit_ui_confirmation("cancel")
        cancel_pending = getattr(self, "_on_cancel_pending", None)
        if cancel_pending is not None:
            cancel_pending()
        matched, _match_type, _candidates = sm.switch_session(thread_id)
        if matched is None:
            return None
        on_change = getattr(self, "_on_thread_change", None)
        if on_change is not None:
            on_change(matched)
        self._emit_status(UIState.IDLE, f"Session: {matched.title[:28]}")
        return matched

    def start_new_session_from_ui(self) -> Any | None:
        """Cancels any pending interrupt before creating a fresh SQLite session from the UI."""
        self._ensure_ui_hooks()
        sm = getattr(self, "session_manager", None)
        if sm is None:
            return None
        self.submit_ui_confirmation("cancel")
        cancel_pending = getattr(self, "_on_cancel_pending", None)
        if cancel_pending is not None:
            cancel_pending()
        rec = sm.create_session()
        on_change = getattr(self, "_on_thread_change", None)
        if on_change is not None:
            on_change(rec)
        self._emit_status(UIState.IDLE, "New session")
        return rec

    def _emit_audio_level(self, level: float) -> None:
        cb = getattr(self, "_on_audio_level", None)
        if cb is None:
            return
        self._ensure_ui_hooks()
        now = time.monotonic()
        min_interval = 1.0 / max(1, int(getattr(config, "UI_ISLAND_WAVEFORM_FPS", 20)))
        clamped = max(0.0, min(1.0, float(level)))
        if clamped > 0.0 and (now - self._last_level_emit) < min_interval:
            return
        self._last_level_emit = now
        with contextlib.suppress(Exception):
            cb(clamped)

    def _emit_status(self, state: UIState, detail: str = "") -> None:
        if self._on_status_change is not None:
            try:
                self._on_status_change(state, detail)
            except Exception as exc:  # noqa: BLE001 - observer failure must not crash voice loop
                print(f"[warn] Status callback failed ({type(exc).__name__}): {exc}")
        snapshot = UIStatusSnapshot(
            state=state,
            detail=detail,
            gmail_dry_run=bool(config.GMAIL_DRY_RUN),
        )
        for observer in list(self._status_observers):
            try:
                observer(snapshot)
            except Exception as exc:  # noqa: BLE001 - observer failure must never crash voice loop
                print(f"[warn] Status observer failed ({type(exc).__name__}): {exc}")

    @staticmethod
    def _is_dismiss(transcript: str) -> bool:
        cleaned = transcript.strip().lower()
        return not cleaned or cleaned in config.DISMISS_PHRASES

    def _capture_and_transcribe(
        self,
        timeout: float,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str | None, float]:
        cb = getattr(self, "_on_audio_level", None)
        try:
            wav_bytes = self.audio_io.record_speech(
                timeout_seconds=timeout,
                on_audio_level=self._emit_audio_level if cb is not None else None,
                cancel_event=cancel_event,
            )
        except TypeError:
            wav_bytes = self.audio_io.record_speech(timeout_seconds=timeout)
        self._emit_audio_level(0.0)
        if wav_bytes is None:
            return None, 0.0
        t0 = time.perf_counter()
        transcript = self.audio_io.transcribe(wav_bytes)
        stt_s = time.perf_counter() - t0
        return transcript, stt_s

    def _speak_with_optional_barge_in(
        self,
        spoken_text: str,
        *,
        allow_barge_in: bool,
    ) -> tuple[float | None, bool]:
        """Speaks `spoken_text`, optionally monitoring for wake-word barge-in."""
        self._ensure_ui_hooks()
        barge_in_event = threading.Event()
        with self._state_lock:
            self._speaking = True
            self._active_barge_in_event = barge_in_event
        on_speaking = getattr(self, "_on_speaking_change", None)
        if on_speaking is not None:
            with contextlib.suppress(Exception):
                on_speaking(True)
        try:
            if not allow_barge_in:
                try:
                    maybe_first = self.audio_io.speak(spoken_text, barge_in_event=barge_in_event)
                except TypeError:
                    maybe_first = self.audio_io.speak(spoken_text)
                first_s = float(maybe_first) if isinstance(maybe_first, (int, float)) else None
                return first_s, barge_in_event.is_set()

            wake_listener = getattr(self, "wake_listener", None)
            predictor = getattr(wake_listener, "_model", None)
            model_key = getattr(wake_listener, "_model_key", None)

            monitor = BargeInMonitor(
                predictor,
                barge_in_event=barge_in_event,
                model_key=model_key,
            )
            with monitor:
                try:
                    maybe_first = self.audio_io.speak(spoken_text, barge_in_event=barge_in_event)
                except TypeError:
                    maybe_first = self.audio_io.speak(spoken_text)

            first_s = float(maybe_first) if isinstance(maybe_first, (int, float)) else None
            return first_s, barge_in_event.is_set()
        finally:
            with self._state_lock:
                self._speaking = False
                if self._active_barge_in_event is barge_in_event:
                    self._active_barge_in_event = None
            if on_speaking is not None:
                with contextlib.suppress(Exception):
                    on_speaking(False)

    def _handle_session_command(self, transcript: str) -> str | None:
        """Handles explicit voice session commands with 0 LLM calls. Returns reply or None."""
        sm = getattr(self, "session_manager", None)
        if sm is None:
            return None
        cmd = parse_session_command(transcript)
        if cmd is None:
            return None

        cancel_pending = getattr(self, "_on_cancel_pending", None)
        on_change = getattr(self, "_on_thread_change", None)

        if cmd.action == "new":
            if cancel_pending is not None:
                cancel_pending()
            rec = sm.create_session()
            if on_change is not None:
                on_change(rec)
            return "Started a new session."

        if cmd.action == "current":
            active = sm.get_active_session()
            if active is None:
                return "There is no active session yet."
            return f"You are in session: {active.title}."

        if cmd.action == "list":
            items = sm.list_sessions(limit=3, include_archived=False)
            if not items:
                return "You have no saved sessions yet."
            summary = ", ".join(f"{i}. {s.title}" for i, s in enumerate(items, start=1))
            return f"Recent sessions: {summary}."

        if cmd.action == "switch":
            if cancel_pending is not None:
                cancel_pending()
            matched, match_type, candidates = sm.switch_session(cmd.target)
            if matched is not None:
                if on_change is not None:
                    on_change(matched)
                return f"Switched to session: {matched.title}."
            if match_type == "ambiguous" and candidates:
                opts = " or ".join(c.title for c in candidates[:3])
                return f"Did you mean {opts}? Please say which session to switch to."
            return f"I couldn't find a session matching '{cmd.target}'."

        return None

    def _handle_command(
        self,
        transcript: str,
        stt_s: float,
        *,
        barge_in_depth: int = 0,
        had_barge_in: bool = False,
    ) -> None:
        print(f"[user] {transcript}")
        self._emit_status(UIState.ACTING, transcript[:40])

        session_reply = self._handle_session_command(transcript)
        if session_reply is not None:
            print(f"[agent] {session_reply}")
            spoken = (
                format_for_speech(session_reply)
                if getattr(config, "SPEECH_SANITIZER_ENABLED", True)
                else session_reply
            )
            if spoken:
                self._speak_with_optional_barge_in(spoken, allow_barge_in=False)
            return

        t_brain = time.perf_counter()
        display_text = self.on_command(transcript)
        brain_s = time.perf_counter() - t_brain

        is_confirm = bool(self._is_confirmation_fn()) if self._is_confirmation_fn else False
        if is_confirm:
            self.begin_confirmation_wait()
        max_barge = int(getattr(config, "BARGE_IN_MAX_CONSECUTIVE", 5))
        allow_barge = (
            bool(getattr(config, "BARGE_IN_ENABLED", True))
            and barge_in_depth < max_barge
        )

        tts_s = 0.0
        tts_first_audio_s: float | None = None
        barged_in = False
        if display_text:
            print(f"[agent] {display_text}")
            spoken_text = (
                format_for_speech(display_text, is_confirmation=is_confirm)
                if getattr(config, "SPEECH_SANITIZER_ENABLED", True)
                else display_text
            )
            if spoken_text:
                t_tts = time.perf_counter()
                tts_first_audio_s, barged_in = self._speak_with_optional_barge_in(
                    spoken_text,
                    allow_barge_in=allow_barge,
                )
                tts_s = time.perf_counter() - t_tts

        vad_wait_s = float(getattr(config, "END_OF_SPEECH_SILENCE", 1.0))
        est_start_s = vad_wait_s + stt_s + brain_s
        turn_wall_s = stt_s + brain_s + tts_s

        first_tag = (
            f" first_audio={tts_first_audio_s:.2f}s"
            if tts_first_audio_s is not None
            else ""
        )
        print(
            f"[perf] stt={stt_s:.2f}s brain={brain_s:.2f}s tts={tts_s:.2f}s{first_tag} "
            f"(est_start={est_start_s:.2f}s incl. {vad_wait_s:.1f}s vad)"
        )

        if self.on_turn_metrics:
            metrics: dict[str, Any] = {
                "vad_wait_s": round(vad_wait_s, 3),
                "stt_s": round(stt_s, 3),
                "brain_s": round(brain_s, 3),
                "tts_s": round(tts_s, 3),
                "est_start_s": round(est_start_s, 3),
                "turn_wall_s": round(turn_wall_s, 3),
                "barge_in": bool(had_barge_in or barged_in),
            }
            if tts_first_audio_s is not None:
                metrics["tts_first_audio_s"] = round(tts_first_audio_s, 3)
            self.on_turn_metrics(metrics)

        if is_confirm:
            self._ensure_ui_hooks()
            if self._ui_confirm_event.is_set():
                ui_choice = self.consume_ui_confirmation()
                if ui_choice is not None:
                    self._handle_command(
                        ui_choice,
                        0.0,
                        barge_in_depth=barge_in_depth,
                        had_barge_in=had_barge_in,
                    )
                    return

        self._ensure_ui_hooks()
        if not barged_in or is_stop_requested() or self._end_session_event.is_set():
            return

        # Barge-in fired: mic stream from BargeInMonitor is already closed and joined.
        self._emit_status(UIState.LISTENING, "Listening...")
        if is_confirm:
            try:
                interrupt_transcript, interrupt_stt_s = self._capture_and_transcribe(
                    config.FINAL_LISTEN_TIMEOUT,
                    cancel_event=self._ui_confirm_event,
                )
            except TypeError:
                interrupt_transcript, interrupt_stt_s = self._capture_and_transcribe(
                    config.FINAL_LISTEN_TIMEOUT
                )
            ui_choice = self.consume_ui_confirmation()
            if ui_choice is not None:
                self._handle_command(
                    ui_choice,
                    0.0,
                    barge_in_depth=barge_in_depth + 1,
                    had_barge_in=True,
                )
                return
        else:
            interrupt_transcript, interrupt_stt_s = self._capture_and_transcribe(
                config.FINAL_LISTEN_TIMEOUT
            )
        if is_stop_requested():
            return

        if is_confirm:
            # Confirmation safety invariant: stop/cancel/empty MUST cancel the pending interrupt.
            action, cleaned = classify_barge_in_phrase(interrupt_transcript or "")
            if action in {"stop", "listen"}:
                self.on_command("cancel")
                return
            self._handle_command(
                cleaned,
                interrupt_stt_s,
                barge_in_depth=barge_in_depth + 1,
                had_barge_in=True,
            )
            return

        action, cleaned = classify_barge_in_phrase(interrupt_transcript or "")
        if action == "stop":
            self._end_session_event.set()
            return
        if action == "listen":
            next_text, next_stt_s = self._capture_and_transcribe(config.FINAL_LISTEN_TIMEOUT)
            if is_stop_requested() or self._end_session_event.is_set():
                return
            next_action, next_cleaned = classify_barge_in_phrase(next_text or "")
            if next_action != "command":
                self._end_session_event.set()
                return
            cleaned = next_cleaned
            interrupt_stt_s = next_stt_s

        self._handle_command(
            cleaned,
            interrupt_stt_s,
            barge_in_depth=barge_in_depth + 1,
            had_barge_in=True,
        )

    def run_once(self) -> None:
        """Waits for one wake word session, handles commands/follow-ups, then returns to SLEEP."""
        self._ensure_ui_hooks()
        if self.pause_event.is_set() and not self._manual_listen_event.is_set():
            self._emit_status(UIState.PAUSED, "Listening paused")
            while (
                self.pause_event.is_set()
                and not self.shutdown_event.is_set()
                and not self._manual_listen_event.is_set()
            ):
                time.sleep(0.2)
            if self.shutdown_event.is_set():
                return
            self._emit_status(UIState.IDLE)

        self._emit_status(UIState.IDLE)
        if self._manual_listen_event.is_set():
            self._manual_listen_event.clear()
            self._wake_cancel_event.clear()
            print("\n[GREET] Manual listen triggered from UI.")
        else:
            self._wake_cancel_event.clear()
            print(f"\n[SLEEP] Listening for '{config.WAKE_WORD}'...")
            try:
                score = self.wake_listener.wait_for_wake_word(
                    cancel_event=self._wake_cancel_event
                )
            except TypeError:
                score = self.wake_listener.wait_for_wake_word()
            if self._manual_listen_event.is_set():
                self._manual_listen_event.clear()
                self._wake_cancel_event.clear()
                print("[GREET] Manual listen triggered from UI.")
            elif self.pause_event.is_set() or self.shutdown_event.is_set():
                return
            else:
                print(f"[GREET] Wake word detected (score={score:.2f})")
        self._emit_status(UIState.LISTENING, "Listening...")

        with self.ducker:
            self._end_session_event.clear()
            try:
                # 1. GREET
                self.audio_io.play_wav(config.YES_SIR_WAV)
                if is_stop_requested() or self._end_session_event.is_set():
                    return

                # 2. LISTEN_PRIMARY (10s)
                print(f"[LISTEN_PRIMARY] Waiting up to {config.PRIMARY_LISTEN_TIMEOUT}s...")
                transcript, stt_s = self._capture_and_transcribe(config.PRIMARY_LISTEN_TIMEOUT)
                if is_stop_requested() or self._end_session_event.is_set():
                    return

                # 3. NUDGE + LISTEN_FINAL (5s) if primary timed out
                if transcript is None:
                    print("[NUDGE] No speech detected. Playing nudge...")
                    self.audio_io.play_wav(config.ANY_WORK_WAV)
                    if is_stop_requested() or self._end_session_event.is_set():
                        return

                    print(f"[LISTEN_FINAL] Waiting up to {config.FINAL_LISTEN_TIMEOUT}s...")
                    transcript, stt_s = self._capture_and_transcribe(config.FINAL_LISTEN_TIMEOUT)
                    if is_stop_requested() or self._end_session_event.is_set():
                        return

                if transcript is None or self._is_dismiss(transcript):
                    print("[SLEEP] Dismissed or silent. Restoring audio.")
                    return

                self._handle_command(transcript, stt_s)

                # 4. FOLLOWUP loop (6s window, or CONFIRM_TIMEOUT while awaiting UI/voice approval)
                while (
                    not self.pause_event.is_set()
                    and not self.shutdown_event.is_set()
                    and not is_stop_requested()
                    and not self._end_session_event.is_set()
                ):
                    with self._ui_confirm_lock:
                        awaiting_confirm = self._awaiting_confirmation
                    if awaiting_confirm:
                        confirm_wait = float(getattr(config, "CONFIRM_TIMEOUT", 20.0))
                        print(f"[CONFIRM] Waiting up to {confirm_wait}s for voice or UI...")
                        try:
                            followup, followup_stt_s = self._capture_and_transcribe(
                                confirm_wait,
                                cancel_event=self._ui_confirm_event,
                            )
                        except TypeError:
                            followup, followup_stt_s = self._capture_and_transcribe(confirm_wait)
                        ui_choice = self.consume_ui_confirmation()
                        if ui_choice is not None:
                            self._handle_command(ui_choice, 0.0)
                            continue
                        if followup is None or self._is_dismiss(followup):
                            print("[SLEEP] Confirmation window closed. Restoring audio.")
                            return
                        self._handle_command(followup, followup_stt_s)
                        continue

                    self._emit_status(UIState.LISTENING, "Follow-up...")
                    print(f"[FOLLOWUP] Listening for {config.FOLLOWUP_WINDOW}s...")
                    followup, followup_stt_s = self._capture_and_transcribe(config.FOLLOWUP_WINDOW)
                    if followup is None or self._is_dismiss(followup):
                        print("[SLEEP] Follow-up window closed. Restoring audio.")
                        return
                    self._handle_command(followup, followup_stt_s)
            finally:
                self.consume_ui_confirmation()
                self._emit_status(UIState.PAUSED if self.pause_event.is_set() else UIState.IDLE)
                if self.on_session_end:
                    self.on_session_end()

    def run_forever(self) -> None:
        """Continuous loop until Ctrl+C or shutdown_event is set."""
        try:
            while not self.shutdown_event.is_set():
                self.run_once()
        except KeyboardInterrupt:
            print("\n[SHUTDOWN] Stopping voice loop cleanly.")
        finally:
            self._emit_status(UIState.STOPPED, "Stopped")
            self.ducker.restore()