import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from sentineldesk import config
from sentineldesk.ui.state import STATE_COLORS, UIState, UIStatusSnapshot


def render_tray_icon(state: UIState, size: int = 64) -> Image.Image:
    """Dynamically renders a crisp 64x64 RGBA shield/badge icon colored for `state`."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = STATE_COLORS.get(state, STATE_COLORS[UIState.IDLE])

    pad = max(2, size // 16)
    # Dark outer shield polygon
    shield = [
        (size // 2, pad),
        (size - pad, size // 5),
        (size - pad - 2, int(size * 0.58)),
        (size // 2, size - pad),
        (pad + 2, int(size * 0.58)),
        (pad, size // 5),
    ]
    draw.polygon(shield, fill="#0F172A", outline=color)

    # Inner colored status badge dot
    dot_r = size // 5
    cx, cy = size // 2, int(size * 0.48)
    draw.ellipse((cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r), fill=color)
    return img


class SystemTrayController:
    """Optional pystray controller running detached with Pause, Stop, Dry-Run, Logs, and Quit."""

    def __init__(
        self,
        *,
        on_toggle_pause: Callable[[bool], None] | None = None,
        on_emergency_stop: Callable[[], None] | None = None,
        on_new_session: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
        logs_dir: Path | None = None,
        icon_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._on_toggle_pause = on_toggle_pause
        self._on_emergency_stop = on_emergency_stop
        self._on_new_session = on_new_session
        self._on_quit = on_quit
        self._logs_dir = Path(logs_dir) if logs_dir is not None else config.LOGS_DIR
        self._icon_factory = icon_factory
        self._icon: Any | None = None
        self._snapshot = UIStatusSnapshot(gmail_dry_run=bool(config.GMAIL_DRY_RUN))
        self.paused = False

    def status_label(self) -> str:
        label = f"SentinelDesk — {self._snapshot.state.value}"
        if self._snapshot.using_fallback:
            label += " (Fallback)"
        return label

    def handle_toggle_pause(self, _icon: Any = None, _item: Any = None) -> None:
        self.paused = not self.paused
        if self._on_toggle_pause is not None:
            self._on_toggle_pause(self.paused)
        self._refresh_icon()

    def handle_new_session(self, _icon: Any = None, _item: Any = None) -> None:
        if self._on_new_session is not None:
            self._on_new_session()

    def handle_emergency_stop(self, _icon: Any = None, _item: Any = None) -> None:
        if self._on_emergency_stop is not None:
            self._on_emergency_stop()

    def handle_toggle_dry_run(self, _icon: Any = None, _item: Any = None) -> None:
        config.GMAIL_DRY_RUN = not bool(config.GMAIL_DRY_RUN)
        self._snapshot = UIStatusSnapshot(
            state=self._snapshot.state,
            detail=self._snapshot.detail,
            gmail_dry_run=bool(config.GMAIL_DRY_RUN),
            using_fallback=self._snapshot.using_fallback,
        )
        self._refresh_icon()

    def handle_open_logs(self, _icon: Any = None, _item: Any = None) -> None:
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(str(self._logs_dir))

    def handle_quit(self, _icon: Any = None, _item: Any = None) -> None:
        if self._on_quit is not None:
            self._on_quit()
        self.stop()

    def on_status_update(self, snapshot: UIStatusSnapshot) -> None:
        self._snapshot = snapshot
        if snapshot.state == UIState.PAUSED:
            self.paused = True
        elif snapshot.state in {UIState.IDLE, UIState.LISTENING, UIState.ACTING, UIState.CONFIRMING}:
            self.paused = False
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        if self._icon is None:
            return
        try:
            self._icon.icon = render_tray_icon(self._snapshot.state)
            self._icon.title = self.status_label()
            self._icon.update_menu()
        except Exception as exc:  # noqa: BLE001 - tray updates must never crash agent
            print(f"[warn] Tray refresh failed ({type(exc).__name__}): {exc}")

    def start(self) -> bool:
        """Starts the detached tray icon. Returns False gracefully if tray is unavailable."""
        try:
            import pystray

            menu = pystray.Menu(
                pystray.MenuItem(lambda _item: self.status_label(), None, enabled=False),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem(
                    lambda _item: "Resume Listening" if self.paused else "Pause Listening",
                    self.handle_toggle_pause,
                ),
                pystray.MenuItem("New Session", self.handle_new_session),
                pystray.MenuItem(
                    "Emergency Stop (Ctrl+Alt+X)",
                    self.handle_emergency_stop,
                ),
                pystray.MenuItem(
                    "Gmail Dry-Run",
                    self.handle_toggle_dry_run,
                    checked=lambda _item: bool(config.GMAIL_DRY_RUN),
                ),
                pystray.MenuItem("Open Logs Folder", self.handle_open_logs),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit", self.handle_quit),
            )
            factory = self._icon_factory or pystray.Icon
            self._icon = factory(
                "SentinelDesk",
                render_tray_icon(self._snapshot.state),
                self.status_label(),
                menu,
            )
            self._icon.run_detached()
            return True
        except Exception as exc:  # noqa: BLE001 - graceful headless degradation
            print(f"[warn] System tray unavailable ({type(exc).__name__}): {exc}")
            self._icon = None
            return False

    def stop(self) -> None:
        icon = self._icon
        self._icon = None
        if icon is not None:
            try:
                icon.stop()
            except Exception as exc:  # noqa: BLE001 - cleanup must not raise
                print(f"[warn] Tray stop failed ({type(exc).__name__}): {exc}")
