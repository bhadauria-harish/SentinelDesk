import threading
import time
from collections.abc import Callable
from enum import Enum, auto
from typing import Any

from sentineldesk import config
from sentineldesk.ui.state import UIState, UIStatusSnapshot
from sentineldesk.voice.audio_io import AudioIO
from sentineldesk.voice.ducking import AudioDucker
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
        pause_event: threading.Event | None = None,
        shutdown_event: threading.Event | None = None,
    ) -> None:
        self.on_command = on_command
        self.on_session_end = on_session_end
        self.on_turn_metrics = on_turn_metrics
        self._status_observers: list[Callable[[UIStatusSnapshot], None]] = []
        self._on_status_change = on_status_change
        self._is_confirmation_fn = is_confirmation_fn
        self.pause_event = pause_event or threading.Event()
        self.shutdown_event = shutdown_event or threading.Event()
        self.wake_listener = WakeWordListener()
        self.audio_io = AudioIO()
        self.ducker = AudioDucker()

    def add_status_observer(self, observer: Callable[[UIStatusSnapshot], None]) -> None:
        if observer not in self._status_observers:
            self._status_observers.append(observer)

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

    def _capture_and_transcribe(self, timeout: float) -> tuple[str | None, float]:
        wav_bytes = self.audio_io.record_speech(timeout_seconds=timeout)
        if wav_bytes is None:
            return None, 0.0
        t0 = time.perf_counter()
        transcript = self.audio_io.transcribe(wav_bytes)
        stt_s = time.perf_counter() - t0
        return transcript, stt_s

    def _handle_command(self, transcript: str, stt_s: float) -> None:
        print(f"[user] {transcript}")
        self._emit_status(UIState.ACTING, transcript[:40])

        t_brain = time.perf_counter()
        display_text = self.on_command(transcript)
        brain_s = time.perf_counter() - t_brain

        tts_s = 0.0
        tts_first_audio_s: float | None = None
        if display_text:
            print(f"[agent] {display_text}")
            is_confirm = bool(self._is_confirmation_fn()) if self._is_confirmation_fn else False
            spoken_text = (
                format_for_speech(display_text, is_confirmation=is_confirm)
                if getattr(config, "SPEECH_SANITIZER_ENABLED", True)
                else display_text
            )
            if spoken_text:
                t_tts = time.perf_counter()
                maybe_first = self.audio_io.speak(spoken_text)
                tts_s = time.perf_counter() - t_tts
                if isinstance(maybe_first, (int, float)):
                    tts_first_audio_s = float(maybe_first)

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
            }
            if tts_first_audio_s is not None:
                metrics["tts_first_audio_s"] = round(tts_first_audio_s, 3)
            self.on_turn_metrics(metrics)

    def run_once(self) -> None:
        """Waits for one wake word session, handles commands/follow-ups, then returns to SLEEP."""
        if self.pause_event.is_set():
            self._emit_status(UIState.PAUSED, "Listening paused")
            while self.pause_event.is_set() and not self.shutdown_event.is_set():
                time.sleep(0.2)
            if self.shutdown_event.is_set():
                return
            self._emit_status(UIState.IDLE)

        self._emit_status(UIState.IDLE)
        print(f"\n[SLEEP] Listening for '{config.WAKE_WORD}'...")
        score = self.wake_listener.wait_for_wake_word()
        if self.pause_event.is_set() or self.shutdown_event.is_set():
            return
        print(f"[GREET] Wake word detected (score={score:.2f})")
        self._emit_status(UIState.LISTENING, "Listening...")

        with self.ducker:
            try:
                # 1. GREET
                self.audio_io.play_wav(config.YES_SIR_WAV)

                # 2. LISTEN_PRIMARY (10s)
                print(f"[LISTEN_PRIMARY] Waiting up to {config.PRIMARY_LISTEN_TIMEOUT}s...")
                transcript, stt_s = self._capture_and_transcribe(config.PRIMARY_LISTEN_TIMEOUT)

                # 3. NUDGE + LISTEN_FINAL (5s) if primary timed out
                if transcript is None:
                    print("[NUDGE] No speech detected. Playing nudge...")
                    self.audio_io.play_wav(config.ANY_WORK_WAV)

                    print(f"[LISTEN_FINAL] Waiting up to {config.FINAL_LISTEN_TIMEOUT}s...")
                    transcript, stt_s = self._capture_and_transcribe(config.FINAL_LISTEN_TIMEOUT)

                if transcript is None or self._is_dismiss(transcript):
                    print("[SLEEP] Dismissed or silent. Restoring audio.")
                    return

                self._handle_command(transcript, stt_s)

                # 4. FOLLOWUP loop (6s window, no "yes sir" repeat)
                while not self.pause_event.is_set() and not self.shutdown_event.is_set():
                    self._emit_status(UIState.LISTENING, "Follow-up...")
                    print(f"[FOLLOWUP] Listening for {config.FOLLOWUP_WINDOW}s...")
                    followup, followup_stt_s = self._capture_and_transcribe(config.FOLLOWUP_WINDOW)
                    if followup is None or self._is_dismiss(followup):
                        print("[SLEEP] Follow-up window closed. Restoring audio.")
                        return
                    self._handle_command(followup, followup_stt_s)
            finally:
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