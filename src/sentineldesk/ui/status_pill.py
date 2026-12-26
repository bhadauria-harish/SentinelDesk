import ctypes
import queue
import sys
import threading

from sentineldesk.ui.state import STATE_COLORS, UIState, UIStatusSnapshot

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

_VISIBLE_STATES = frozenset(
    {UIState.LISTENING, UIState.ACTING, UIState.CONFIRMING, UIState.STOPPED}
)


def _apply_noactivate_styles(hwnd: int) -> None:
    """Marks the Win32 pill window non-activating and hidden from Alt+Tab."""
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
    except Exception as exc:  # noqa: BLE001 - best-effort Win32 styling
        print(f"[warn] Could not apply WS_EX_NOACTIVATE to pill ({type(exc).__name__}): {exc}")


class StatusPillWindow:
    """Borderless, topmost, non-focus-stealing tkinter pill running in a daemon thread."""

    def __init__(self) -> None:
        self._updates: queue.Queue[UIStatusSnapshot | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def on_status_update(self, snapshot: UIStatusSnapshot) -> None:
        self._updates.put(snapshot)

    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="sentineldesk-status-pill",
            daemon=True,
        )
        self._thread.start()
        return True

    def _run_loop(self) -> None:
        try:
            import tkinter as tk
        except Exception as exc:  # noqa: BLE001 - tkinter optional on headless builds
            print(f"[warn] Status pill unavailable ({type(exc).__name__}): {exc}")
            return

        try:
            root = tk.Tk()
        except Exception as exc:  # noqa: BLE001 - no display available
            print(f"[warn] Status pill display unavailable ({type(exc).__name__}): {exc}")
            return

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg="#0F172A")

        dot = tk.Label(root, text="●", font=("Segoe UI", 12, "bold"), bg="#0F172A", fg="#64748B")
        dot.pack(side="left", padx=(12, 6), pady=8)

        label = tk.Label(
            root,
            text="IDLE",
            font=("Segoe UI", 10, "bold"),
            bg="#0F172A",
            fg="#F8FAFC",
        )
        label.pack(side="left", padx=(0, 14), pady=8)

        root.update_idletasks()
        _apply_noactivate_styles(root.winfo_id())
        root.withdraw()

        def _position() -> None:
            root.update_idletasks()
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
            w = root.winfo_reqwidth()
            h = root.winfo_reqheight()
            root.geometry(f"+{max(0, sw - w - 24)}+{max(0, sh - h - 72)}")

        def _poll() -> None:
            if self._stop_event.is_set():
                root.destroy()
                return
            latest: UIStatusSnapshot | None = None
            closed = False
            while True:
                try:
                    item = self._updates.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    closed = True
                    break
                latest = item

            if closed:
                root.destroy()
                return

            if latest is not None:
                color = STATE_COLORS.get(latest.state, STATE_COLORS[UIState.IDLE])
                detail = latest.detail.strip()
                if len(detail) > 36:
                    detail = detail[:33].rstrip() + "..."
                text = f"{latest.state.value}: {detail}" if detail else latest.state.value
                dot.configure(fg=color)
                label.configure(text=text)
                if latest.state in _VISIBLE_STATES:
                    _position()
                    root.deiconify()
                    _apply_noactivate_styles(root.winfo_id())
                else:
                    root.withdraw()

            root.after(100, _poll)

        root.after(100, _poll)
        try:
            root.mainloop()
        except Exception as exc:  # noqa: BLE001 - UI loop must not crash app
            print(f"[warn] Status pill loop exited ({type(exc).__name__}): {exc}")

    def close(self) -> None:
        self._stop_event.set()
        self._updates.put(None)
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
