import queue
from pathlib import Path

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

from sentineldesk import config
from sentineldesk.voice.audio_io import resolve_input_device


class WakeWordListener:
    """Listens locally on CPU (ONNX) until the configured wake word is detected."""

    def __init__(
        self,
        wake_word: str = config.WAKE_WORD,
        threshold: float = config.WAKE_WORD_THRESHOLD,
    ) -> None:
        self.wake_word = str(wake_word)
        self.threshold = threshold
        wake_path = Path(self.wake_word)
        if wake_path.suffix.lower() == ".onnx" and not wake_path.exists():
            raise FileNotFoundError(
                f"Custom wake-word model not found: {wake_path}. "
                "Place your trained .onnx file in assets/models/ or set WAKE_WORD to a built-in model."
            )
        # openWakeWord keys prediction scores by model stem for custom .onnx paths
        self._model_key = wake_path.stem if wake_path.suffix.lower() == ".onnx" else self.wake_word
        self._model = Model(
            wakeword_models=[self.wake_word],
            inference_framework="onnx",
        )

    def wait_for_wake_word(self) -> float:
        """Blocks until wake word is detected, then closes the mic and returns the score."""
        device = resolve_input_device()
        device_info = sd.query_devices(device, "input")
        native_sr = int(device_info["default_samplerate"])
        native_blocksize = round(config.WAKE_CHUNK_SIZE * native_sr / config.SAMPLE_RATE)

        audio_queue: queue.Queue[np.ndarray] = queue.Queue()

        def _callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                print(f"[wake_word] audio status: {status}")
            audio_queue.put(indata[:, 0].copy())

        with sd.InputStream(
            device=device,
            samplerate=native_sr,
            channels=config.CHANNELS,
            dtype="int16",
            blocksize=native_blocksize,
            callback=_callback,
        ):
            while True:
                try:
                    chunk = audio_queue.get(timeout=2.0)
                except queue.Empty as exc:
                    raise TimeoutError("Microphone stopped delivering audio.") from exc

                if native_sr != config.SAMPLE_RATE:
                    x_old = np.linspace(0, 1, len(chunk), endpoint=False)
                    x_new = np.linspace(0, 1, config.WAKE_CHUNK_SIZE, endpoint=False)
                    chunk = np.interp(x_new, x_old, chunk).astype(np.int16)

                prediction = self._model.predict(chunk)
                score = float(prediction.get(self._model_key, 0.0))

                if score >= self.threshold:
                    self._model.reset()
                    return score