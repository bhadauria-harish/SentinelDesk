import asyncio
import io
import queue
import tempfile
import time
from collections import deque
from pathlib import Path

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from silero_vad import load_silero_vad

from sentineldesk import config
from sentineldesk.brain.providers import create_stt_client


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

    def speak(self, text: str) -> None:
        """Synthesizes text with edge-tts and plays it synchronously."""
        if not text.strip():
            return

        async def _synth(out_path: str) -> None:
            communicate = edge_tts.Communicate(text=text, voice=config.TTS_VOICE)
            await communicate.save(out_path)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            asyncio.run(_synth(str(tmp_path)))
            data, sr = sf.read(tmp_path)
            sd.play(data, sr)
            sd.wait()
        finally:
            tmp_path.unlink(missing_ok=True)

    def record_speech(self, timeout_seconds: float) -> bytes | None:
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

        with sd.InputStream(
            device=device,
            samplerate=native_sr,
            channels=config.CHANNELS,
            dtype="float32",
            blocksize=native_blocksize,
            callback=_callback,
        ):
            while True:
                if not speech_started and (time.monotonic() - start_time) >= timeout_seconds:
                    return None

                try:
                    chunk = audio_queue.get(timeout=2.0)
                except queue.Empty as exc:
                    raise TimeoutError("Microphone stopped delivering audio.") from exc

                if native_sr != config.SAMPLE_RATE:
                    x_old = np.linspace(0, 1, len(chunk), endpoint=False)
                    x_new = np.linspace(0, 1, config.VAD_CHUNK_SIZE, endpoint=False)
                    chunk = np.interp(x_new, x_old, chunk).astype(np.float32)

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