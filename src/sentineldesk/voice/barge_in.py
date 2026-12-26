import contextlib
import queue
import re
import threading
import time
from collections.abc import Callable
from typing import Any, Self

import numpy as np
import sounddevice as sd

from sentineldesk import config

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|hello)\s+)?(?:jarvis|buddy)[\s,.:;!?-]+",
    re.IGNORECASE,
)
_WAKE_ONLY_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|hello)\s+)?(?:jarvis|buddy)\s*$",
    re.IGNORECASE,
)
_EDGE_PUNCT_RE = re.compile(r"^[\s,.!?;:'\"-]+|[\s,.!?;:'\"-]+$")

_STOP_PHRASES = frozenset(
    {
        "stop",
        "stop talking",
        "be quiet",
        "quiet",
        "shut up",
        "silence",
        "cancel",
        "nevermind",
        "never mind",
        "halt",
    }
)
_LISTEN_PHRASES = frozenset({"listen", "wait", "hold on"})


def classify_barge_in_phrase(transcript: str) -> tuple[str, str]:
    """Classifies a barge-in transcript into ('stop' | 'listen' | 'command', cleaned_text)."""
    raw = str(transcript or "").strip()
    if not raw:
        return "stop", ""

    # Strip leading wake-word residue while preserving original casing of any command text
    trimmed = _EDGE_PUNCT_RE.sub("", raw)
    if _WAKE_ONLY_RE.match(trimmed):
        return "stop", ""

    without_wake = _WAKE_PREFIX_RE.sub("", raw).strip()
    cleaned_display = _EDGE_PUNCT_RE.sub("", without_wake).strip()
    normalized = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", cleaned_display)).strip().lower()

    if not normalized or normalized in _STOP_PHRASES:
        return "stop", ""
    if normalized in _LISTEN_PHRASES:
        return "listen", ""
    return "command", cleaned_display


class BargeInMonitor:
    """
    Lightweight wake-word monitor active only during TTS playback.
    Closes its InputStream and joins its thread deterministically on exit.
    """

    def __init__(
        self,
        predictor: Any,
        *,
        barge_in_event: threading.Event | None = None,
        threshold: float | None = None,
        cooldown_s: float | None = None,
        on_trigger: Callable[[], Any] | None = None,
        model_key: str | None = None,
        clock: Callable[[], float] | None = None,
        device_resolver: Callable[[], int | None] | None = None,
    ) -> None:
        self._predictor = predictor
        self.barge_in_event = barge_in_event or threading.Event()
        self.threshold = float(
            threshold
            if threshold is not None
            else getattr(config, "BARGE_IN_WAKE_THRESHOLD", 0.75)
        )
        self.cooldown_s = float(
            cooldown_s
            if cooldown_s is not None
            else getattr(config, "BARGE_IN_COOLDOWN_SECONDS", 0.4)
        )
        self._on_trigger = on_trigger or sd.stop
        self._model_key = model_key
        self._clock = clock or time.monotonic
        self._device_resolver = device_resolver
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: Any | None = None
        self._start_time: float = 0.0
        self.degraded = False

    def _reset_predictor(self) -> None:
        reset_fn = getattr(self._predictor, "reset", None)
        if callable(reset_fn):
            with contextlib.suppress(Exception):
                reset_fn()

    def _extract_score(self, prediction: Any) -> float:
        if isinstance(prediction, dict):
            if self._model_key and self._model_key in prediction:
                return float(prediction[self._model_key])
            return max((float(v) for v in prediction.values()), default=0.0)
        try:
            return float(prediction)
        except (TypeError, ValueError):
            return 0.0

    def process_frame(self, frame: np.ndarray, *, now: float | None = None) -> bool:
        """Scores one 16 kHz int16 frame. Returns True if barge-in triggered."""
        if self._stop_event.is_set() or self.barge_in_event.is_set():
            return self.barge_in_event.is_set()
        current_time = self._clock() if now is None else now
        if self._start_time == 0.0:
            self._start_time = current_time

        prediction = self._predictor.predict(frame)
        if (current_time - self._start_time) < self.cooldown_s:
            return False

        score = self._extract_score(prediction)
        if score >= self.threshold:
            self.barge_in_event.set()
            if self._on_trigger is not None:
                with contextlib.suppress(Exception):
                    self._on_trigger()
            return True
        return False

    def start(self) -> bool:
        """Starts the background mic monitor. Degrades gracefully if full-duplex input fails."""
        if self._predictor is None:
            self.degraded = True
            return False

        self._stop_event.clear()
        self._reset_predictor()
        self._start_time = self._clock()

        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=16)

        try:
            if self._device_resolver is not None:
                device = self._device_resolver()
            else:
                from sentineldesk.voice.audio_io import resolve_input_device

                device = resolve_input_device()
            device_info = sd.query_devices(device, "input")
            native_sr = int(device_info["default_samplerate"])
            native_blocksize = round(config.WAKE_CHUNK_SIZE * native_sr / config.SAMPLE_RATE)

            def _callback(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
                if self._stop_event.is_set():
                    return
                with contextlib.suppress(queue.Full):
                    audio_queue.put_nowait(indata[:, 0].copy())

            stream = sd.InputStream(
                device=device,
                samplerate=native_sr,
                channels=config.CHANNELS,
                dtype="int16",
                blocksize=native_blocksize,
                callback=_callback,
            )
            stream.start()
            self._stream = stream
        except Exception as exc:  # noqa: BLE001 - graceful full-duplex degradation
            print(f"[warn] Barge-in monitor unavailable ({type(exc).__name__}): {exc}")
            self.degraded = True
            self._stream = None
            return False

        def _worker() -> None:
            while not self._stop_event.is_set() and not self.barge_in_event.is_set():
                try:
                    chunk = audio_queue.get(timeout=0.08)
                except queue.Empty:
                    continue
                if native_sr != config.SAMPLE_RATE:
                    x_old = np.linspace(0, 1, len(chunk), endpoint=False)
                    x_new = np.linspace(0, 1, config.WAKE_CHUNK_SIZE, endpoint=False)
                    chunk = np.interp(x_new, x_old, chunk).astype(np.int16)
                try:
                    if self.process_frame(chunk):
                        return
                except Exception as exc:  # noqa: BLE001 - never crash TTS on wake predictor error
                    print(f"[warn] Barge-in scoring failed ({type(exc).__name__}): {exc}")
                    return

        self._thread = threading.Thread(
            target=_worker,
            name="sentineldesk-barge-in",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        stream = self._stream
        self._stream = None
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.stop()
            with contextlib.suppress(Exception):
                stream.close()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()
