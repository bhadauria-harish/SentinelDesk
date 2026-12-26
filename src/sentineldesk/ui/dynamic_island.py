import ctypes
import math
import sys
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from sentineldesk import config
from sentineldesk.ui.island_model import (
    MAX_DRAWER_SESSIONS,
    IslandLayoutSpec,
    IslandMode,
    compute_centered_geometry,
    format_specialist_badge,
    get_layout_spec,
    truncate_text,
)
from sentineldesk.ui.state import UIState, UIStatusSnapshot

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

_BG_COLOR = "#0D0F14"
_TEXT_PRIMARY = "#F8FAFC"
_TEXT_MUTED = "#94A3B8"


def _apply_noactivate_styles(hwnd: int) -> None:
    """Marks the Win32 Island window non-activating and hidden from Alt+Tab."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
    except Exception as exc:  # noqa: BLE001 - best-effort Win32 styling
        print(f"[warn] Could not apply WS_EX_NOACTIVATE to island ({type(exc).__name__}): {exc}")


class WaveformWidget(QWidget):
    """CPU-light 5-bar QPainter waveform widget throttled to <= 20 FPS."""

    def __init__(self, parent: QWidget | None = None, *, color: str = "#3B82F6") -> None:
        super().__init__(parent)
        self.setFixedSize(24, 14)
        self._color = QColor(color)
        self._level = 0.0
        self._phase = 0.0
        self._active = False
        fps = max(1, min(20, int(getattr(config, "UI_ISLAND_WAVEFORM_FPS", 20))))
        self._interval_ms = max(50, int(1000 / fps))
        self._timer = QTimer(self)
        self._timer.setInterval(self._interval_ms)
        self._timer.timeout.connect(self._tick)

    @property
    def is_animating(self) -> bool:
        return self._timer.isActive()

    @property
    def interval_ms(self) -> int:
        return self._interval_ms

    def set_color(self, hex_color: str) -> None:
        self._color = QColor(hex_color)
        if self.isVisible():
            self.update()

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, float(level)))
        if self._active and self.isVisible():
            self.update()

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if self._active:
            if not self._timer.isActive():
                self._timer.start()
        elif self._timer.isActive():
            self._timer.stop()
            self._level = 0.0
            self.update()

    def _tick(self) -> None:
        self._phase += 0.35
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._color)

        bar_count = 5
        bar_w = 2.5
        gap = 2.5
        total_w = bar_count * bar_w + (bar_count - 1) * gap
        start_x = (self.width() - total_w) / 2.0
        center_y = self.height() / 2.0
        max_h = float(self.height() - 1)
        min_h = 3.0

        for idx in range(bar_count):
            wave = 0.5 + 0.5 * math.sin(self._phase + idx * 0.9)
            amplitude = max(0.18, self._level) if self._active else 0.12
            bar_h = min_h + (max_h - min_h) * amplitude * (0.4 + 0.6 * wave)
            x = start_x + idx * (bar_w + gap)
            y = center_y - bar_h / 2.0
            painter.drawRoundedRect(QRectF(x, y, bar_w, bar_h), 1.25, 1.25)


class _StatusDot(QWidget):
    """Tiny colored status indicator dot painted cleanly with QPainter."""

    def __init__(self, parent: QWidget | None = None, *, color: str = "#64748B") -> None:
        super().__init__(parent)
        self.setFixedSize(7, 7)
        self._color = QColor(color)

    def set_color(self, hex_color: str) -> None:
        self._color = QColor(hex_color)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(QRectF(0.5, 0.5, 6.0, 6.0))


def _make_pill_button(
    text: str,
    *,
    bg: str = "#1E2430",
    fg: str = "#F8FAFC",
    hover_bg: str = "#2C3445",
    padding: str = "0px 8px",
    font_size: int = 10,
    height: int = 20,
    bold: bool = True,
) -> QPushButton:
    btn = QPushButton(text)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFixedHeight(height)
    radius = max(6, height // 2 - 1)
    weight = "600" if bold else "500"
    btn.setStyleSheet(
        f"QPushButton {{ background: {bg}; color: {fg}; border: none; border-radius: {radius}px; "
        f"padding: {padding}; font-family: 'Segoe UI'; font-size: {font_size}px; "
        f"font-weight: {weight}; }}"
        f"QPushButton:hover {{ background: {hover_bg}; }}"
        f"QPushButton:disabled {{ background: #1A1E26; color: #64748B; }}"
    )
    return btn


class DynamicIslandWindow(QWidget):
    """Frameless, transparent, non-focus-stealing PySide6 Dynamic Island anchored top-center."""

    def __init__(
        self,
        *,
        on_listen: Callable[[], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_toggle_pause: Callable[[bool], None] | None = None,
        on_confirm: Callable[[], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
        on_new_session: Callable[[], None] | None = None,
        on_select_session: Callable[[str], None] | None = None,
        list_sessions_fn: Callable[[], list[Any]] | None = None,
        animation_ms: int | None = None,
        top_margin: int | None = None,
    ) -> None:
        super().__init__(None)
        self._on_listen = on_listen
        self._on_stop = on_stop
        self._on_toggle_pause = on_toggle_pause
        self._on_confirm = on_confirm
        self._on_cancel = on_cancel
        self._on_new_session = on_new_session
        self._on_select_session = on_select_session
        self._list_sessions_fn = list_sessions_fn
        self._animation_ms = int(
            animation_ms
            if animation_ms is not None
            else getattr(config, "UI_ISLAND_ANIMATION_MS", 220)
        )
        self._top_margin = int(
            top_margin
            if top_margin is not None
            else getattr(config, "UI_ISLAND_TOP_MARGIN", 6)
        )

        self._snapshot = UIStatusSnapshot()
        self._hovered = False
        self._drawer_open = False
        self._confirm_locked = False
        self._last_confirm_prompt = ""
        self._mode = IslandMode.COMPACT
        self._spec: IslandLayoutSpec = get_layout_spec(self._snapshot)
        self.session_row_buttons: list[QPushButton] = []

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)

        self._anim = QPropertyAnimation(self, b"geometry", self)
        self._anim.setDuration(self._animation_ms)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._build_ui()
        self._apply_mode(animate=False)

    @property
    def mode(self) -> IslandMode:
        return self._mode

    @property
    def target_spec(self) -> IslandLayoutSpec:
        return self._spec

    @property
    def waveform_timer_active(self) -> bool:
        return self.listen_wave.is_animating or self.acting_wave.is_animating

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget(self)
        self._stack.setStyleSheet("background: transparent;")
        outer.addWidget(self._stack)

        self._pages: dict[IslandMode, QWidget] = {}

        # 1. COMPACT (IDLE)
        compact = QWidget()
        cl = QHBoxLayout(compact)
        cl.setContentsMargins(8, 2, 8, 2)
        cl.setSpacing(6)
        self.compact_dot = _StatusDot(color="#64748B")
        self.compact_label = QLabel("SentinelDesk")
        self.compact_label.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-family: 'Segoe UI'; font-size: 11px; font-weight: 600;"
        )
        cl.addStretch(1)
        cl.addWidget(self.compact_dot)
        cl.addWidget(self.compact_label)
        cl.addStretch(1)
        self._add_page(IslandMode.COMPACT, compact)

        # 2. HOVER_ACTIONS (IDLE + hover)
        hover_page = QWidget()
        hl = QHBoxLayout(hover_page)
        hl.setContentsMargins(8, 3, 8, 3)
        hl.setSpacing(4)
        self.listen_btn = _make_pill_button(
            "Listen", bg="#1D4ED8", hover_bg="#2563EB", padding="0px 7px", height=22
        )
        self.new_btn = _make_pill_button("New", padding="0px 7px", height=22)
        self.sessions_btn = _make_pill_button("Sessions", padding="0px 7px", height=22)
        self.pause_btn = _make_pill_button("Pause", padding="0px 7px", height=22)
        self.listen_btn.clicked.connect(self._handle_listen_click)
        self.new_btn.clicked.connect(self._handle_new_session_click)
        self.sessions_btn.clicked.connect(self._handle_open_drawer)
        self.pause_btn.clicked.connect(lambda: self._handle_pause_click(True))
        for btn in (self.listen_btn, self.new_btn, self.sessions_btn, self.pause_btn):
            hl.addWidget(btn)
        self._add_page(IslandMode.HOVER_ACTIONS, hover_page)

        # 3. LISTENING
        listen_page = QWidget()
        ll = QHBoxLayout(listen_page)
        ll.setContentsMargins(8, 3, 8, 3)
        ll.setSpacing(6)
        self.listen_wave = WaveformWidget(color="#3B82F6")
        self.listen_label = QLabel("Listening...")
        self.listen_label.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-family: 'Segoe UI'; font-size: 11px; font-weight: 600;"
        )
        self.stop_listen_btn = _make_pill_button(
            "Stop", bg="#991B1B", hover_bg="#B91C1C", padding="0px 8px", height=22
        )
        self.stop_listen_btn.clicked.connect(self._handle_stop_click)
        ll.addWidget(self.listen_wave)
        ll.addWidget(self.listen_label, 1)
        ll.addWidget(self.stop_listen_btn)
        self._add_page(IslandMode.LISTENING, listen_page)

        # 4. ACTING / SPEAKING
        acting_page = QWidget()
        al = QHBoxLayout(acting_page)
        al.setContentsMargins(8, 3, 8, 3)
        al.setSpacing(6)
        self.acting_wave = WaveformWidget(color="#F59E0B")
        self.specialist_badge = QLabel("")
        self.specialist_badge.setStyleSheet(
            "background: #1E293B; color: #E2E8F0; border-radius: 5px; padding: 1px 5px; "
            "font-family: 'Segoe UI'; font-size: 9px; font-weight: 700;"
        )
        self.specialist_badge.setVisible(False)
        self.acting_label = QLabel("Working...")
        self.acting_label.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-family: 'Segoe UI'; font-size: 11px; font-weight: 500;"
        )
        self.stop_acting_btn = _make_pill_button(
            "Stop", bg="#991B1B", hover_bg="#B91C1C", padding="0px 8px", height=22
        )
        self.stop_acting_btn.clicked.connect(self._handle_stop_click)
        al.addWidget(self.acting_wave)
        al.addWidget(self.specialist_badge)
        al.addWidget(self.acting_label, 1)
        al.addWidget(self.stop_acting_btn)
        self._add_page(IslandMode.ACTING, acting_page)

        # 5. CONFIRMING
        confirm_page = QWidget()
        cfl = QVBoxLayout(confirm_page)
        cfl.setContentsMargins(10, 6, 10, 6)
        cfl.setSpacing(4)
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.confirm_dot = _StatusDot(color="#F97316")
        confirm_title = QLabel("Confirmation Required")
        confirm_title.setStyleSheet(
            "color: #FDBA74; font-family: 'Segoe UI'; font-size: 10px; font-weight: 700;"
        )
        top_row.addWidget(self.confirm_dot)
        top_row.addWidget(confirm_title)
        top_row.addStretch(1)
        self.confirm_prompt_label = QLabel("")
        self.confirm_prompt_label.setWordWrap(True)
        self.confirm_prompt_label.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-family: 'Segoe UI'; font-size: 10px;"
        )
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.confirm_btn = _make_pill_button(
            "Confirm", bg="#EA580C", hover_bg="#F97316", padding="0px 10px", height=24
        )
        self.cancel_btn = _make_pill_button(
            "Cancel", bg="#1E2430", hover_bg="#334155", padding="0px 10px", height=24
        )
        self.confirm_btn.clicked.connect(lambda: self._handle_confirm_decision(True))
        self.cancel_btn.clicked.connect(lambda: self._handle_confirm_decision(False))
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.confirm_btn)
        cfl.addLayout(top_row)
        cfl.addWidget(self.confirm_prompt_label, 1)
        cfl.addLayout(btn_row)
        self._add_page(IslandMode.CONFIRMING, confirm_page)

        # 6. PAUSED
        paused_page = QWidget()
        pl = QHBoxLayout(paused_page)
        pl.setContentsMargins(8, 2, 8, 2)
        pl.setSpacing(6)
        self.paused_dot = _StatusDot(color="#8B5CF6")
        self.paused_label = QLabel("Paused")
        self.paused_label.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-family: 'Segoe UI'; font-size: 11px; font-weight: 600;"
        )
        self.resume_btn = _make_pill_button(
            "Resume", bg="#6D28D9", hover_bg="#7C3AED", padding="0px 8px", height=20
        )
        self.resume_btn.clicked.connect(lambda: self._handle_pause_click(False))
        pl.addWidget(self.paused_dot)
        pl.addWidget(self.paused_label, 1)
        pl.addWidget(self.resume_btn)
        self._add_page(IslandMode.PAUSED, paused_page)

        # 7. STOPPED
        stopped_page = QWidget()
        stl = QHBoxLayout(stopped_page)
        stl.setContentsMargins(8, 2, 8, 2)
        stl.setSpacing(6)
        self.stopped_dot = _StatusDot(color="#EF4444")
        self.stopped_label = QLabel("Stopped")
        self.stopped_label.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-family: 'Segoe UI'; font-size: 11px; font-weight: 600;"
        )
        stl.addStretch(1)
        stl.addWidget(self.stopped_dot)
        stl.addWidget(self.stopped_label)
        stl.addStretch(1)
        self._add_page(IslandMode.STOPPED, stopped_page)

        # 8. SESSIONS_DRAWER
        drawer_page = QWidget()
        dl = QVBoxLayout(drawer_page)
        dl.setContentsMargins(10, 8, 10, 8)
        dl.setSpacing(5)
        dhead = QHBoxLayout()
        dtitle = QLabel("Sessions")
        dtitle.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-family: 'Segoe UI'; font-size: 11px; font-weight: 700;"
        )
        self.drawer_new_btn = _make_pill_button(
            "+ New", bg="#1D4ED8", hover_bg="#2563EB", padding="0px 8px", height=20
        )
        self.drawer_close_btn = _make_pill_button("Close", padding="0px 8px", height=20)
        self.drawer_new_btn.clicked.connect(self._handle_new_session_click)
        self.drawer_close_btn.clicked.connect(self._handle_close_drawer)
        dhead.addWidget(dtitle)
        dhead.addStretch(1)
        dhead.addWidget(self.drawer_new_btn)
        dhead.addWidget(self.drawer_close_btn)
        dl.addLayout(dhead)

        self._sessions_scroll = QScrollArea()
        self._sessions_scroll.setWidgetResizable(True)
        self._sessions_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._sessions_scroll.setStyleSheet("background: transparent;")
        self._sessions_list_host = QWidget()
        self._sessions_list_host.setStyleSheet("background: transparent;")
        self._sessions_list_layout = QVBoxLayout(self._sessions_list_host)
        self._sessions_list_layout.setContentsMargins(0, 0, 0, 0)
        self._sessions_list_layout.setSpacing(3)
        self._sessions_scroll.setWidget(self._sessions_list_host)
        dl.addWidget(self._sessions_scroll, 1)
        self._add_page(IslandMode.SESSIONS_DRAWER, drawer_page)

    def _add_page(self, mode: IslandMode, widget: QWidget) -> None:
        self._pages[mode] = widget
        self._stack.addWidget(widget)

    def _handle_listen_click(self) -> None:
        self._drawer_open = False
        if self._on_listen is not None:
            self._on_listen()

    def _handle_stop_click(self) -> None:
        if self._on_stop is not None:
            self._on_stop()

    def _handle_pause_click(self, pause: bool) -> None:
        self._drawer_open = False
        if self._on_toggle_pause is not None:
            self._on_toggle_pause(pause)

    def _handle_new_session_click(self) -> None:
        self._drawer_open = False
        if self._on_new_session is not None:
            self._on_new_session()
        self._apply_mode(animate=True)

    def _handle_open_drawer(self) -> None:
        self._drawer_open = True
        self._populate_sessions()
        self._apply_mode(animate=True)

    def _handle_close_drawer(self) -> None:
        self._drawer_open = False
        self._apply_mode(animate=True)

    def _handle_select_session(self, thread_id: str) -> None:
        self._drawer_open = False
        if self._on_select_session is not None:
            self._on_select_session(thread_id)
        self._apply_mode(animate=True)

    def _handle_confirm_decision(self, approved: bool) -> None:
        if self._confirm_locked:
            return
        self._confirm_locked = True
        self.confirm_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        if approved:
            if self._on_confirm is not None:
                self._on_confirm()
        elif self._on_cancel is not None:
            self._on_cancel()

    def _populate_sessions(self) -> None:
        while self._sessions_list_layout.count():
            child = self._sessions_list_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.deleteLater()
        self.session_row_buttons.clear()

        records: list[Any] = []
        if self._list_sessions_fn is not None:
            try:
                records = list(self._list_sessions_fn() or [])[:MAX_DRAWER_SESSIONS]
            except Exception as exc:  # noqa: BLE001 - UI refresh must not raise
                print(f"[warn] Failed to load sessions for drawer ({type(exc).__name__}): {exc}")

        if not records:
            empty = QLabel("No saved sessions yet.")
            empty.setStyleSheet(
                f"color: {_TEXT_MUTED}; font-family: 'Segoe UI'; font-size: 11px; padding: 12px;"
            )
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._sessions_list_layout.addWidget(empty)
            self._sessions_list_layout.addStretch(1)
            return

        active_id = self._snapshot.session_id
        for rec in records:
            tid = str(getattr(rec, "thread_id", ""))
            title = truncate_text(getattr(rec, "title", tid) or "New session", 24)
            domain = format_specialist_badge(getattr(rec, "last_domain", ""))
            turns = int(getattr(rec, "turn_count", 0))
            is_active = tid == active_id and bool(tid)
            prefix = "● " if is_active else ""
            meta = f"{domain} · {turns}t" if domain else f"{turns}t"
            btn = _make_pill_button(
                f"{prefix}{title} ({meta})",
                bg="#1D293B" if is_active else "#151922",
                fg=_TEXT_PRIMARY if is_active else "#CBD5E1",
                hover_bg="#263348",
                padding="0px 8px",
                font_size=10,
                height=22,
                bold=is_active,
            )
            btn.setStyleSheet(btn.styleSheet() + "QPushButton { text-align: left; }")
            btn.clicked.connect(lambda _checked=False, s_id=tid: self._handle_select_session(s_id))
            self._sessions_list_layout.addWidget(btn)
            self.session_row_buttons.append(btn)

        self._sessions_list_layout.addStretch(1)

    def _compute_target_rect(self, spec: IslandLayoutSpec) -> QRect:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.geometry()
            sx, sy, sw = geo.x(), geo.y(), geo.width()
        else:
            sx, sy, sw = 0, 0, 1920
        x, y, w, h = compute_centered_geometry(
            sx, sy, sw, self._top_margin, spec.width, spec.height
        )
        return QRect(x, y, w, h)

    def _apply_mode(self, *, animate: bool = True) -> None:
        spec = get_layout_spec(
            self._snapshot,
            hovered=self._hovered,
            drawer_open=self._drawer_open,
        )
        self._spec = spec
        self._mode = spec.mode

        page_key = IslandMode.ACTING if spec.mode == IslandMode.SPEAKING else spec.mode
        self._stack.setCurrentWidget(self._pages[page_key])

        # Update dynamic labels and colors
        if spec.mode == IslandMode.COMPACT:
            badge_text = truncate_text(self._snapshot.session_title, 14)
            show_title = badge_text if badge_text and badge_text != "New session" else "SentinelDesk"
            self.compact_label.setText(show_title)
            self.compact_dot.set_color(spec.accent_color)
        elif spec.mode == IslandMode.LISTENING:
            detail = truncate_text(self._snapshot.detail or "Listening...", 18)
            self.listen_label.setText(detail)
            self.listen_wave.set_color(spec.accent_color)
        elif spec.mode in {IslandMode.ACTING, IslandMode.SPEAKING}:
            self.acting_wave.set_color(spec.accent_color)
            badge = format_specialist_badge(self._snapshot.specialist)
            if badge:
                self.specialist_badge.setText(badge)
                self.specialist_badge.setVisible(True)
            else:
                self.specialist_badge.setVisible(False)
            fallback_lbl = "Speaking..." if spec.mode == IslandMode.SPEAKING else "Working..."
            self.acting_label.setText(truncate_text(self._snapshot.detail or fallback_lbl, 22))
        elif spec.mode == IslandMode.CONFIRMING:
            prompt = (
                self._snapshot.confirmation_prompt
                or self._snapshot.detail
                or "Confirm or cancel this action."
            )
            self.confirm_prompt_label.setText(prompt)
            self.confirm_btn.setEnabled(not self._confirm_locked)
            self.cancel_btn.setEnabled(not self._confirm_locked)
        elif spec.mode == IslandMode.STOPPED:
            self.stopped_label.setText(truncate_text(self._snapshot.detail or "Stopped", 20))

        # Keep waveform animation timer stopped completely outside active audio/acting modes
        self.listen_wave.set_active(spec.mode == IslandMode.LISTENING)
        self.acting_wave.set_active(spec.mode in {IslandMode.ACTING, IslandMode.SPEAKING})

        target = self._compute_target_rect(spec)
        if animate and self.isVisible() and self._animation_ms > 0:
            self._anim.stop()
            self._anim.setStartValue(self.geometry())
            self._anim.setEndValue(target)
            self._anim.start()
        else:
            self._anim.stop()
            self.setGeometry(target)
        self.update()

    def apply_snapshot(self, snapshot: UIStatusSnapshot) -> None:
        prev_state = self._snapshot.state
        self._snapshot = snapshot
        if snapshot.state == UIState.CONFIRMING:
            prompt_key = snapshot.confirmation_prompt or snapshot.detail
            if prev_state != UIState.CONFIRMING or prompt_key != self._last_confirm_prompt:
                self._confirm_locked = False
                self._last_confirm_prompt = prompt_key
            self._drawer_open = False
        else:
            self._confirm_locked = False
            self._last_confirm_prompt = ""
        self._apply_mode(animate=True)

    def apply_audio_level(self, level: float) -> None:
        if self._mode == IslandMode.LISTENING:
            self.listen_wave.set_level(level)
        elif self._mode in {IslandMode.ACTING, IslandMode.SPEAKING}:
            self.acting_wave.set_level(level)

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        if self._snapshot.state == UIState.IDLE and not self._drawer_open:
            self._apply_mode(animate=True)
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        if self._snapshot.state == UIState.IDLE and not self._drawer_open:
            self._apply_mode(animate=True)
        super().leaveEvent(event)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        try:
            _apply_noactivate_styles(int(self.winId()))
        except Exception as exc:  # noqa: BLE001 - offscreen/platform safety
            print(f"[warn] Island winId unavailable ({type(exc).__name__}): {exc}")

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        radius = min(float(self._spec.corner_radius), rect.height() / 2.0)

        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        painter.fillPath(path, QColor(_BG_COLOR))
        painter.setPen(QPen(QColor(self._spec.border_color), 1.0))
        painter.drawPath(path)

    def closeEvent(self, event: Any) -> None:
        self._anim.stop()
        self.listen_wave.set_active(False)
        self.acting_wave.set_active(False)
        super().closeEvent(event)


class DynamicIslandController(QObject):
    """Thread-safe signal bridge connecting worker threads to DynamicIslandWindow."""

    snapshot_received = Signal(object)
    audio_level_received = Signal(float)

    def __init__(self, **window_kwargs: Any) -> None:
        super().__init__()
        self.window = DynamicIslandWindow(**window_kwargs)
        self.snapshot_received.connect(self.window.apply_snapshot)
        self.audio_level_received.connect(self.window.apply_audio_level)

    def on_status_update(self, snapshot: UIStatusSnapshot) -> None:
        self.snapshot_received.emit(snapshot)

    def on_audio_level(self, level: float) -> None:
        self.audio_level_received.emit(float(level))

    def start(self) -> bool:
        self.window.show()
        return True

    def close(self) -> None:
        self.window.close()
