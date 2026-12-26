import threading
import time

import numpy as np

from sentineldesk.safety import emergency_stop
from sentineldesk.voice import audio_io as audio_io_module
from sentineldesk.voice.audio_io import AudioIO, resample_audio, split_tts_sentences


class _MockDucker:
    def __init__(self) -> None:
        self.entries = 0
        self.exits = 0

    def __enter__(self):
        self.entries += 1
        return self

    def __exit__(self, *_args):
        self.exits += 1


def _make_bare_audio_io() -> AudioIO:
    # Avoid loading Silero VAD / STT client in pure TTS unit tests
    return object.__new__(AudioIO)


def test_split_tts_sentences_preserves_filenames_and_versions():
    text = (
        "I inspected `config.py` in **v2.0** and found pi is 3.14, per Dr. Smith. "
        "Everything passed cleanly! Ready for the next step?"
    )
    chunks = split_tts_sentences(text, min_chars=20, max_chars=120)
    assert len(chunks) >= 2
    joined = " ".join(chunks)
    assert "config.py" in joined
    assert "v2.0" in joined
    assert "3.14" in joined
    assert "`" not in joined
    assert "**" not in joined
    # Ensure config.py, v2.0, 3.14, and Dr. Smith were never split mid-token
    assert any("config.py" in c for c in chunks)
    assert any("v2.0" in c for c in chunks)
    assert any("3.14" in c for c in chunks)
    assert any("Dr. Smith" in c for c in chunks)


def test_pipelined_tts_prefetches_while_playing_and_ducks_once():
    io = _make_bare_audio_io()
    ducker = _MockDucker()
    chunk1_play_done = threading.Event()
    chunk2_prefetched_before_chunk1_finished = False
    play_order: list[float] = []
    synth_order: list[str] = []

    def _fake_synth(chunk: str) -> tuple[np.ndarray, int]:
        nonlocal chunk2_prefetched_before_chunk1_finished
        idx = len(synth_order) + 1
        synth_order.append(chunk)
        if idx == 2 and not chunk1_play_done.is_set():
            chunk2_prefetched_before_chunk1_finished = True
        return np.full(10, float(idx), dtype=np.float32), 24000

    def _fake_play(audio: np.ndarray, _sr: int) -> None:
        val = float(audio[0])
        play_order.append(val)
        if val == 1.0:
            time.sleep(0.05)
            chunk1_play_done.set()

    text = (
        "First sentence is long enough to be its own TTS chunk. "
        "Second sentence is also long enough to overlap playback."
    )
    first_audio_s = io.speak_pipelined(
        text,
        ducker=ducker,
        synth_fn=_fake_synth,
        play_fn=_fake_play,
    )

    assert first_audio_s is not None and first_audio_s >= 0.0
    assert chunk2_prefetched_before_chunk1_finished
    assert play_order == [1.0, 2.0]
    assert ducker.entries == 1
    assert ducker.exits == 1


def test_pipelined_tts_aborts_immediately_on_emergency_stop(monkeypatch):
    io = _make_bare_audio_io()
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
        emergency_stop.request_stop()

    text = (
        "First sentence is long enough for chunk one. "
        "Second sentence is long enough for chunk two. "
        "Third sentence is long enough for chunk three."
    )
    io.speak_pipelined(text, synth_fn=_fake_synth, play_fn=_fake_play)

    assert played == [1.0]
    assert stop_calls >= 1


def test_audio_resamples_to_output_device_native_rate(monkeypatch):
    monkeypatch.setattr(
        audio_io_module.sd,
        "query_devices",
        lambda kind=None: {"default_samplerate": 48000} if kind == "output" else {},
    )
    dst_sr = audio_io_module.get_output_sample_rate(24000)
    assert dst_sr == 48000

    src = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
    resampled = resample_audio(src, 24000, dst_sr)
    assert resampled.dtype == np.float32
    assert len(resampled) == 4800
    assert np.isclose(resampled[0], src[0], atol=1e-4)
    assert np.isclose(resampled[-1], src[-1], atol=0.01)
