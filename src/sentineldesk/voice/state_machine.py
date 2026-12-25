import time
from collections.abc import Callable
from enum import Enum, auto
from typing import Any

from sentineldesk import config
from sentineldesk.voice.audio_io import AudioIO
from sentineldesk.voice.ducking import AudioDucker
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
    ) -> None:
        self.on_command = on_command
        self.on_session_end = on_session_end
        self.on_turn_metrics = on_turn_metrics
        self.wake_listener = WakeWordListener()
        self.audio_io = AudioIO()
        self.ducker = AudioDucker()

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

        t_brain = time.perf_counter()
        reply = self.on_command(transcript)
        brain_s = time.perf_counter() - t_brain

        tts_s = 0.0
        if reply:
            print(f"[agent] {reply}")
            t_tts = time.perf_counter()
            self.audio_io.speak(reply)
            tts_s = time.perf_counter() - t_tts

        vad_wait_s = float(getattr(config, "END_OF_SPEECH_SILENCE", 1.0))
        est_start_s = vad_wait_s + stt_s + brain_s
        turn_wall_s = stt_s + brain_s + tts_s

        print(
            f"[perf] stt={stt_s:.2f}s brain={brain_s:.2f}s tts={tts_s:.2f}s "
            f"(est_start={est_start_s:.2f}s incl. {vad_wait_s:.1f}s vad)"
        )

        if self.on_turn_metrics:
            self.on_turn_metrics(
                {
                    "vad_wait_s": round(vad_wait_s, 3),
                    "stt_s": round(stt_s, 3),
                    "brain_s": round(brain_s, 3),
                    "tts_s": round(tts_s, 3),
                    "est_start_s": round(est_start_s, 3),
                    "turn_wall_s": round(turn_wall_s, 3),
                }
            )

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
                while True:
                    print(f"[FOLLOWUP] Listening for {config.FOLLOWUP_WINDOW}s...")
                    followup, followup_stt_s = self._capture_and_transcribe(config.FOLLOWUP_WINDOW)
                    if followup is None or self._is_dismiss(followup):
                        print("[SLEEP] Follow-up window closed. Restoring audio.")
                        return
                    self._handle_command(followup, followup_stt_s)
            finally:
                if self.on_session_end:
                    self.on_session_end()

    def run_forever(self) -> None:
        """Continuous loop until Ctrl+C."""
        try:
            while True:
                self.run_once()
        except KeyboardInterrupt:
            print("\n[SHUTDOWN] Stopping voice loop cleanly.")
        finally:
            self.ducker.restore()