import ctypes
import os
import threading
from collections.abc import Callable
from ctypes import wintypes

_STOP_EVENT = threading.Event()
_CALLBACKS_LOCK = threading.Lock()
_ON_STOP_CALLBACKS: list[Callable[[], None]] = []

# Win32 RegisterHotKey constants
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_NOREPEAT = 0x4000
_VK_X = 0x58  # Default: Ctrl+Alt+X


def request_stop(reason: str = "Emergency stop hotkey pressed") -> None:
    """Signals the active graph turn to halt immediately and runs registered stop hooks."""
    _STOP_EVENT.set()
    print(f"[STOP] {reason}")
    with _CALLBACKS_LOCK:
        callbacks = list(_ON_STOP_CALLBACKS)
    for cb in callbacks:
        try:
            cb()
        except Exception as exc:  # noqa: BLE001 - one failing hook must not block other stop hooks
            print(f"[warn] Stop callback error: {exc}")


def is_stop_requested() -> bool:
    return _STOP_EVENT.is_set()


def clear_stop() -> None:
    _STOP_EVENT.clear()


def register_stop_callback(callback: Callable[[], None]) -> None:
    with _CALLBACKS_LOCK:
        if callback not in _ON_STOP_CALLBACKS:
            _ON_STOP_CALLBACKS.append(callback)


def unregister_stop_callback(callback: Callable[[], None]) -> None:
    with _CALLBACKS_LOCK:
        if callback in _ON_STOP_CALLBACKS:
            _ON_STOP_CALLBACKS.remove(callback)


class GlobalStopHotkey:
    """
    Registers a system-wide Windows hotkey (default: Ctrl+Alt+X) on a daemon thread
    using native RegisterHotKey—no admin privileges or global keylogger hooks required.
    """

    def __init__(
        self,
        *,
        modifiers: int = _MOD_CONTROL | _MOD_ALT | _MOD_NOREPEAT,
        vk_code: int = _VK_X,
        hotkey_label: str = "Ctrl+Alt+X",
        hotkey_id: int = 1,
    ) -> None:
        self._modifiers = modifiers
        self._vk_code = vk_code
        self._label = hotkey_label
        self._hotkey_id = hotkey_id
        self._thread: threading.Thread | None = None
        self._win_tid: int | None = None
        self._ready = threading.Event()
        self._registered = False

    @property
    def active(self) -> bool:
        return self._registered

    def start(self) -> bool:
        if os.name != "nt":
            return False
        if self._thread is not None and self._thread.is_alive():
            return self._registered

        self._ready.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="global-stop-hotkey",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return self._registered

    def _run_loop(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._win_tid = kernel32.GetCurrentThreadId()

        ok = bool(user32.RegisterHotKey(None, self._hotkey_id, self._modifiers, self._vk_code))
        self._registered = ok
        self._ready.set()
        if not ok:
            print(
                f"[warn] Could not register global stop hotkey {self._label} "
                "(already in use by another app)."
            )
            return

        print(f"[safety] Global Emergency Stop active: press {self._label} anytime to halt.")
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == _WM_HOTKEY and msg.wParam == self._hotkey_id:
                    request_stop(f"Emergency stop ({self._label}) triggered")
        finally:
            user32.UnregisterHotKey(None, self._hotkey_id)
            self._registered = False

    def stop(self) -> None:
        if os.name == "nt" and self._win_tid is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._win_tid, _WM_QUIT, 0, 0)
            except OSError as exc:
                print(f"[warn] Failed to signal emergency stop thread: {exc}")
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
            self._win_tid = None