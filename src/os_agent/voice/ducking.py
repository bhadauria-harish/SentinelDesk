import os
import comtypes
from pycaw.pycaw import AudioUtilities

from os_agent import config


class AudioDucker:
    """Ducks other Windows audio sessions on wake and guarantees restoration."""

    def __init__(self, duck_level: float = config.DUCK_VOLUME_LEVEL) -> None:
        self.duck_level = duck_level
        self._own_pid = os.getpid()
        self._saved_volumes: dict[int, float] = {}

    def duck(self) -> None:
        comtypes.CoInitialize()
        try:
            sessions = AudioUtilities.GetAllSessions()
            for session in sessions:
                if session.Process is None or session.Process.pid == self._own_pid:
                    continue
                pid = session.Process.pid
                volume = session.SimpleAudioVolume
                current_vol = volume.GetMasterVolume()

                if pid not in self._saved_volumes:
                    self._saved_volumes[pid] = current_vol

                volume.SetMasterVolume(min(current_vol, self.duck_level), None)
        finally:
            comtypes.CoUninitialize()

    def restore(self) -> None:
        if not self._saved_volumes:
            return
        comtypes.CoInitialize()
        try:
            sessions = AudioUtilities.GetAllSessions()
            for session in sessions:
                if session.Process is None:
                    continue
                pid = session.Process.pid
                if pid in self._saved_volumes:
                    session.SimpleAudioVolume.SetMasterVolume(
                        self._saved_volumes[pid], None
                    )
            self._saved_volumes.clear()
        finally:
            comtypes.CoUninitialize()

    def __enter__(self) -> "AudioDucker":
        self.duck()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.restore()