import time
from collections.abc import Callable
from enum import Enum, auto

from os_agent import config
from os_agent.voice.audio_io import AudioIO
from os_agent.voice.ducking import AudioDucker
from os_agent.voice.wake_word import WakeWordListener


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
        is_awaiting_confirmation: Callable[[], bool] | None = None,
    ) -> None:
        self.on_command = on_command
        self.on_session_end = on_session_end
        self.is_awaiting_confirmation = is_awaiting_confirmation
        self.wake_listener = WakeWordListener()
        self.audio_io = AudioIO()
        self.ducker = AudioDucker()

    @staticmethod
    def _is_dismiss(transcript: str) -> bool:
        cleaned = transcript.strip().lower()
        return not cleaned or cleaned in config.DISMISS_PHRASES

    def _capture_and_transcribe(self, timeout: float) -> str | None:
        wav_bytes = self.audio_io.record_speech(timeout_seconds=timeout)
        if wav_bytes is None:
            return None
        return self.audio_io.transcribe(wav_bytes)

    def _handle_command(self, transcript: str) -> None:
        print(f"[user] {transcript}")
        reply = self.on_command(transcript)
        if reply:
            print(f"[agent] {reply}")
            self.audio_io.speak(reply)

    def run_once(self) -> None:
        """Waits for one wake word session, handles commands/follow-ups, then returns to SLEEP."""
        print(f"\n[SLEEP] Listening for '{config.WAKE_WORD}'...")
        score = self.wake_listener.wait_for_wake_word()
        print(f"[GREET] Wake word detected (score={score:.2f})")

        with self.ducker:
            try:
                # 1. GREET
                self.audio_io.play_wav(config.YES_SIR_WAV)

                # 2. LISTEN_PRIMARY (10s)
                print(f"[LISTEN_PRIMARY] Waiting up to {config.PRIMARY_LISTEN_TIMEOUT}s...")
                transcript = self._capture_and_transcribe(config.PRIMARY_LISTEN_TIMEOUT)

                # 3. NUDGE + LISTEN_FINAL (5s) if primary timed out
                if transcript is None:
                    print("[NUDGE] No speech detected. Playing nudge...")
                    self.audio_io.play_wav(config.ANY_WORK_WAV)

                    print(f"[LISTEN_FINAL] Waiting up to {config.FINAL_LISTEN_TIMEOUT}s...")
                    transcript = self._capture_and_transcribe(config.FINAL_LISTEN_TIMEOUT)

                if transcript is None or self._is_dismiss(transcript):
                    print("[SLEEP] Dismissed or silent. Restoring audio.")
                    return

                self._handle_command(transcript)

                # 4. FOLLOWUP / CONFIRM loop
                while True:
                    awaiting_confirm = bool(
                        self.is_awaiting_confirmation and self.is_awaiting_confirmation()
                    )
                    window = config.CONFIRM_TIMEOUT if awaiting_confirm else config.FOLLOWUP_WINDOW
                    label = "CONFIRM" if awaiting_confirm else "FOLLOWUP"
                    print(f"[{label}] Listening for {window}s...")

                    followup = self._capture_and_transcribe(window)
                    if followup is None or not followup.strip():
                        print(f"[SLEEP] {label} window closed. Restoring audio.")
                        return
                    if not awaiting_confirm and self._is_dismiss(followup):
                        print("[SLEEP] Follow-up dismissed. Restoring audio.")
                        return
                    self._handle_command(followup)
            finally:
                if self.on_session_end:
                    self.on_session_end()

    def run_forever(self) -> None:
        """Continuous loop until Ctrl+C."""
        try:
            while True:
                try:
                    self.run_once()
                except Exception as exc:  # noqa: BLE001 - keep daemon loop alive on transient errors
                    print(f"[ERROR] Session failed: {exc}")
                    time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[SHUTDOWN] Stopping voice loop cleanly.")
        finally:
            self.ducker.restore()