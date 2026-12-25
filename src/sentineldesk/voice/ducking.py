import os
from typing import Self

import comtypes
from pycaw.pycaw import AudioUtilities

from sentineldesk import config


class AudioDucker:
    """Ducks other Windows audio sessions on wake and restores them safely."""

    def __init__(self, duck_level: float = config.DUCK_VOLUME_LEVEL) -> None:
        self.duck_level = duck_level
        self._own_pid = os.getpid()
        # pid -> (original_volume, applied_duck_volume)
        self._saved_volumes: dict[int, tuple[float, float]] = {}

    def duck(self) -> None:
        comtypes.CoInitialize()
        try:
            sessions = AudioUtilities.GetAllSessions()
            for session in sessions:
                if session.Process is None or session.Process.pid == self._own_pid:
                    continue
                pid = session.Process.pid
                try:
                    volume = session.SimpleAudioVolume
                    current_vol = volume.GetMasterVolume()
                    target_vol = min(current_vol, self.duck_level)

                    if pid not in self._saved_volumes:
                        self._saved_volumes[pid] = (current_vol, target_vol)

                    volume.SetMasterVolume(target_vol, None)
                except (comtypes.COMError, OSError):
                    continue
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
                    original_vol, applied_vol = self._saved_volumes[pid]
                    try:
                        current_vol = session.SimpleAudioVolume.GetMasterVolume()
                        # Only restore if the user hasn't manually changed the volume
                        if abs(current_vol - applied_vol) <= 0.02:
                            session.SimpleAudioVolume.SetMasterVolume(original_vol, None)
                    except (comtypes.COMError, OSError):
                        continue
            self._saved_volumes.clear()
        finally:
            comtypes.CoUninitialize()

    def __enter__(self) -> Self:
        self.duck()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.restore()