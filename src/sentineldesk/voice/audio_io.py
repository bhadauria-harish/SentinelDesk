import asyncio
import contextlib
import io
import queue
import re
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from silero_vad import load_silero_vad

from sentineldesk import config
from sentineldesk.brain.providers import create_stt_client
from sentineldesk.safety.emergency_stop import is_stop_requested

_ABBREVIATIONS = frozenset(
    {"dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e"}
)
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*")
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MARKDOWN_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_BOLD_ITALIC_RE = re.compile(r"\*{1,3}([^*]+)\*{1,3}")


def _clean_text_for_tts(text: str) -> str:
    cleaned = _CODE_FENCE_RE.sub("", str(text or ""))
    cleaned = cleaned.replace("`", "")
    cleaned = _MARKDOWN_HEADING_RE.sub("", cleaned)
    cleaned = _MARKDOWN_BULLET_RE.sub("", cleaned)
    cleaned = _BOLD_ITALIC_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def _is_protected_period(text: str, dot_index: int) -> bool:
    """Returns True when a period belongs to a filename, version, decimal, or abbreviation."""
    prev_ch = text[dot_index - 1] if dot_index > 0 else ""
    next_ch = text[dot_index + 1] if dot_index + 1 < len(text) else ""

    # Decimals and versions: 3.14, v2.0
    if prev_ch.isdigit() and next_ch.isdigit():
        return True
    # Filenames / extensions: config.py, archive.tar.gz (alnum directly followed by alnum)
    if prev_ch.isalnum() and next_ch.isalnum():
        return True

    # Common abbreviations ending at dot_index (e.g., Dr., Mr., e.g., i.e.)
    start = dot_index - 1
    while start >= 0 and (text[start].isalpha() or text[start] == "."):
        start -= 1
    token = text[start + 1 : dot_index].lower()
    if token in _ABBREVIATIONS:
        return True
    # Single-letter middle/dotted abbreviation (e.g., "U.S.")
    return len(token) == 1 and token.isalpha() and next_ch.isalpha()


def _split_long_clause(chunk: str, max_chars: int) -> list[str]:
    if len(chunk) <= max_chars:
        return [chunk]

    parts: list[str] = []
    remaining = chunk.strip()
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = -1
        for sep in ("; ", ": ", ", "):
            pos = window.rfind(sep)
            if pos > split_at:
                split_at = pos + 1  # Keep punctuation with the left clause
        if split_at <= 0:
            space_pos = window.rfind(" ")
            split_at = space_pos if space_pos > 0 else max_chars
        left = remaining[:split_at].strip()
        if left:
            parts.append(left)
        remaining = remaining[split_at:].strip()

    if remaining:
        parts.append(remaining)
    return parts


def split_tts_sentences(
    text: str,
    min_chars: int | None = None,
    max_chars: int | None = None,
) -> list[str]:
    """Splits spoken text into natural TTS chunks without breaking filenames, versions, or decimals."""
    min_len = int(min_chars if min_chars is not None else config.TTS_MIN_CHUNK_CHARS)
    max_len = int(max_chars if max_chars is not None else config.TTS_MAX_CHUNK_CHARS)
    cleaned = _clean_text_for_tts(text)
    if not cleaned:
        return []

    raw_sentences: list[str] = []
    buf: list[str] = []
    length = len(cleaned)

    for idx, ch in enumerate(cleaned):
        if ch in "\r\n":
            piece = "".join(buf).strip()
            if piece:
                raw_sentences.append(piece)
            buf.clear()
            continue

        buf.append(ch)
        if ch in ".?!":
            if ch == "." and _is_protected_period(cleaned, idx):
                continue
            next_ch = cleaned[idx + 1] if idx + 1 < length else ""
            if next_ch and not next_ch.isspace() and next_ch not in "\"')]":
                continue
            piece = "".join(buf).strip()
            if piece:
                raw_sentences.append(piece)
            buf.clear()

    tail = "".join(buf).strip()
    if tail:
        raw_sentences.append(tail)

    # Split overly long sentences at clause boundaries
    sized: list[str] = []
    for sentence in raw_sentences:
        sized.extend(_split_long_clause(sentence, max_len))

    # Merge tiny adjacent fragments so edge-tts isn't hit with micro-requests
    merged: list[str] = []
    for piece in sized:
        if (
            merged
            and (len(merged[-1]) < min_len or len(piece) < min_len)
            and len(merged[-1]) + 1 + len(piece) <= max_len
        ):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)

    return merged


def get_output_sample_rate(fallback_sr: int) -> int:
    """Returns the default output device's native sample rate, or `fallback_sr` on error."""
    try:
        info = sd.query_devices(kind="output")
        sr = int(info["default_samplerate"])
        if sr > 0:
            return sr
    except (KeyError, TypeError, ValueError, sd.PortAudioError):
        pass
    return fallback_sr


def resample_audio(data: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resamples 1D or 2D audio to float32 at `dst_sr` using NumPy linear interpolation."""
    arr = np.asarray(data, dtype=np.float32)
    if src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr or arr.shape[0] == 0:
        return arr

    src_len = arr.shape[0]
    dst_len = max(1, round(src_len * dst_sr / src_sr))
    x_old = np.linspace(0.0, 1.0, src_len, endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)

    if arr.ndim == 1:
        return np.interp(x_new, x_old, arr).astype(np.float32)

    channels = [
        np.interp(x_new, x_old, arr[:, ch]).astype(np.float32)
        for ch in range(arr.shape[1])
    ]
    return np.column_stack(channels).astype(np.float32)


def resolve_input_device(device_index: int | None = config.MIC_DEVICE_INDEX) -> int | None:
    """Returns configured input device if available, else falls back to system default (None)."""
    if device_index is None:
        return None
    try:
        info = sd.query_devices(device_index, "input")
        if info.get("max_input_channels", 0) > 0:
            return device_index
    except (ValueError, sd.PortAudioError):
        pass
    print(f"[audio_io] Mic device {device_index} unavailable; falling back to default input.")
    return None


class AudioIO:
    """Handles VAD-gated recording, Groq Whisper STT, local WAV playback, and edge-tts."""

    def __init__(self) -> None:
        self._vad = load_silero_vad(onnx=True)
        self._stt_provider, self._stt_model, self._stt_client = create_stt_client()

    def play_wav(self, path: Path) -> None:
        """Plays a local WAV file synchronously (mic stream is closed during playback)."""
        data, sr = sf.read(path)
        sd.play(data, sr)
        sd.wait()

    def _synthesize_to_audio(self, text: str) -> tuple[np.ndarray, int]:
        async def _synth(out_path: str) -> None:
            communicate = edge_tts.Communicate(text=text, voice=config.TTS_VOICE)
            await communicate.save(out_path)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            asyncio.run(_synth(str(tmp_path)))
            data, sr = sf.read(tmp_path, dtype="float32")
            return np.asarray(data, dtype=np.float32), int(sr)
        finally:
            tmp_path.unlink(missing_ok=True)

    def _play_audio(
        self,
        data: np.ndarray,
        src_sr: int,
        *,
        barge_in_event: threading.Event | None = None,
    ) -> None:
        dst_sr = get_output_sample_rate(src_sr)
        aligned = resample_audio(data, src_sr, dst_sr)
        sd.play(aligned, dst_sr)
        if barge_in_event is None:
            sd.wait()
            return
        try:
            stream = sd.get_stream()
        except Exception:  # noqa: BLE001 - fallback cleanly in mocked environments
            stream = None
        if stream is None:
            sd.wait()
            return
        while getattr(stream, "active", False):
            if is_stop_requested() or barge_in_event.is_set():
                sd.stop()
                return
            time.sleep(0.03)

    def speak_pipelined(
        self,
        text: str,
        *,
        stop_check: Callable[[], bool] | None = None,
        barge_in_event: threading.Event | None = None,
        ducker: Any | None = None,
        synth_fn: Callable[[str], tuple[np.ndarray, int]] | None = None,
        play_fn: Callable[[np.ndarray, int], None] | None = None,
    ) -> float | None:
        """
        Synthesizes sentence N+1 while playing sentence N, aligned to output native sample rate.
        Returns `tts_first_audio_s` (seconds until first chunk starts playing), or None if skipped.
        """
        chunks = split_tts_sentences(text)
        if not chunks:
            return None

        def _stopped() -> bool:
            return (
                is_stop_requested()
                or (barge_in_event is not None and barge_in_event.is_set())
                or (stop_check is not None and bool(stop_check()))
            )

        if _stopped():
            return None

        synthesize = synth_fn or self._synthesize_to_audio
        play = play_fn or (
            lambda audio, sr: self._play_audio(audio, sr, barge_in_event=barge_in_event)
        )
        t_start = time.perf_counter()
        first_audio_s: float | None = None

        ctx = ducker if ducker is not None else contextlib.nullcontext()
        with ctx:
            if len(chunks) == 1:
                audio, sr = synthesize(chunks[0])
                if _stopped():
                    sd.stop()
                    return None
                first_audio_s = time.perf_counter() - t_start
                play(audio, sr)
                return first_audio_s

            abort_event = threading.Event()
            ready_queue: queue.Queue[tuple[int, np.ndarray | None, int, Exception | None] | None] = (
                queue.Queue(maxsize=2)
            )

            def _producer() -> None:
                try:
                    for idx, chunk in enumerate(chunks):
                        if abort_event.is_set() or _stopped():
                            return
                        try:
                            audio, sr = synthesize(chunk)
                            item: tuple[int, np.ndarray | None, int, Exception | None] = (
                                idx,
                                audio,
                                sr,
                                None,
                            )
                        except Exception as exc:  # noqa: BLE001 - forward synth error to consumer
                            item = (idx, None, 0, exc)
                        while not abort_event.is_set() and not _stopped():
                            try:
                                ready_queue.put(item, timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        if abort_event.is_set() or _stopped():
                            return
                finally:
                    with contextlib.suppress(queue.Full):
                        ready_queue.put(None, timeout=0.1)

            worker = threading.Thread(target=_producer, name="sentineldesk-tts-prefetch", daemon=True)
            worker.start()

            try:
                while True:
                    if _stopped():
                        abort_event.set()
                        sd.stop()
                        break

                    try:
                        item = ready_queue.get(timeout=0.1)
                    except queue.Empty:
                        if not worker.is_alive():
                            break
                        continue

                    if item is None:
                        break

                    _, audio, sr, err = item
                    if err is not None:
                        raise err
                    if _stopped():
                        abort_event.set()
                        sd.stop()
                        break

                    if first_audio_s is None:
                        first_audio_s = time.perf_counter() - t_start
                    play(audio, sr)  # type: ignore[arg-type]

                    if _stopped():
                        abort_event.set()
                        sd.stop()
                        break
            finally:
                abort_event.set()
                while not ready_queue.empty():
                    with contextlib.suppress(queue.Empty):
                        ready_queue.get_nowait()
                worker.join(timeout=2.0)

        return first_audio_s

    def speak(
        self,
        text: str,
        *,
        barge_in_event: threading.Event | None = None,
    ) -> float | None:
        """Synthesizes text with edge-tts and plays it (pipelined when TTS_PIPELINED is True)."""
        if not text.strip():
            return None
        if getattr(config, "TTS_PIPELINED", True):
            return self.speak_pipelined(text, barge_in_event=barge_in_event)

        t_start = time.perf_counter()
        audio, sr = self._synthesize_to_audio(text)
        if is_stop_requested() or (barge_in_event is not None and barge_in_event.is_set()):
            sd.stop()
            return None
        first_audio_s = time.perf_counter() - t_start
        self._play_audio(audio, sr, barge_in_event=barge_in_event)
        return first_audio_s

    def record_speech(
        self,
        timeout_seconds: float,
        *,
        on_audio_level: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bytes | None:
        """
        Listens with Silero VAD up to `timeout_seconds`.
        Returns 16 kHz mono WAV bytes if valid speech is detected, else None (zero API cost).
        """
        device = resolve_input_device()
        device_info = sd.query_devices(device, "input")
        native_sr = int(device_info["default_samplerate"])
        native_blocksize = round(config.VAD_CHUNK_SIZE * native_sr / config.SAMPLE_RATE)
        chunk_duration = config.VAD_CHUNK_SIZE / config.SAMPLE_RATE  # 0.032s

        audio_queue: queue.Queue[np.ndarray] = queue.Queue()

        def _callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                print(f"[audio_io] audio status: {status}")
            audio_queue.put(indata[:, 0].copy())

        self._vad.reset_states()
        pre_roll: deque[np.ndarray] = deque(maxlen=8)  # ~256ms lead-in to prevent clipping
        recorded_chunks: list[np.ndarray] = []
        speech_started = False
        speech_duration = 0.0
        silence_duration = 0.0
        start_time = time.monotonic()
        recording_start = start_time
        last_audio_at = start_time
        last_level_at = 0.0
        level_interval = 1.0 / max(1, int(getattr(config, "UI_ISLAND_WAVEFORM_FPS", 20)))

        with sd.InputStream(
            device=device,
            samplerate=native_sr,
            channels=config.CHANNELS,
            dtype="float32",
            blocksize=native_blocksize,
            callback=_callback,
        ):
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                if is_stop_requested():
                    return None
                if not speech_started and (time.monotonic() - start_time) >= timeout_seconds:
                    return None

                try:
                    chunk = audio_queue.get(timeout=0.1)
                    last_audio_at = time.monotonic()
                except queue.Empty as exc:
                    if (time.monotonic() - last_audio_at) >= 2.0:
                        raise TimeoutError("Microphone stopped delivering audio.") from exc
                    continue

                if native_sr != config.SAMPLE_RATE:
                    x_old = np.linspace(0, 1, len(chunk), endpoint=False)
                    x_new = np.linspace(0, 1, config.VAD_CHUNK_SIZE, endpoint=False)
                    chunk = np.interp(x_new, x_old, chunk).astype(np.float32)

                if on_audio_level is not None:
                    now = time.monotonic()
                    if (now - last_level_at) >= level_interval:
                        last_level_at = now
                        rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
                        level = max(0.0, min(1.0, rms * 8.0))
                        with contextlib.suppress(Exception):
                            on_audio_level(level)

                speech_prob = float(self._vad(torch.from_numpy(chunk), config.SAMPLE_RATE).item())

                if speech_prob >= config.VAD_THRESHOLD:
                    if not speech_started:
                        speech_started = True
                        recording_start = time.monotonic()
                        recorded_chunks.extend(pre_roll)
                        pre_roll.clear()
                    speech_duration += chunk_duration
                    silence_duration = 0.0
                    recorded_chunks.append(chunk)
                elif speech_started:
                    silence_duration += chunk_duration
                    recorded_chunks.append(chunk)
                    if silence_duration >= config.END_OF_SPEECH_SILENCE:
                        break
                else:
                    pre_roll.append(chunk)

                if speech_started and (time.monotonic() - recording_start) >= config.MAX_RECORDING_SECONDS:
                    break

        if on_audio_level is not None:
            with contextlib.suppress(Exception):
                on_audio_level(0.0)

        if speech_duration < config.MIN_SPEECH_DURATION:
            return None

        audio_array = np.concatenate(recorded_chunks)
        buffer = io.BytesIO()
        sf.write(buffer, audio_array, config.SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()

    def transcribe(self, wav_bytes: bytes) -> str:
        """Sends recorded WAV bytes to the configured Whisper STT provider (Groq or OpenAI)."""
        response = self._stt_client.audio.transcriptions.create(
            file=("command.wav", wav_bytes),
            model=self._stt_model,
            language="en",
            prompt=(
                "SentinelDesk, Hey Buddy, Hello Buddy, Jarvis, WhatsApp, Chrome, Edge, VS Code, "
                "Spotify, Calculator, Notepad, File Explorer, Task Manager, Settings, Desktop, "
                "Downloads, Documents, Antigravity, GitHub, Instagram, Gmail."
            ),
            response_format="text",
        )
        return str(response).strip()