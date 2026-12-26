import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class UIState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    ACTING = "ACTING"
    CONFIRMING = "CONFIRMING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"


STATE_COLORS: dict[UIState, str] = {
    UIState.IDLE: "#64748B",        # Slate
    UIState.LISTENING: "#3B82F6",   # Blue
    UIState.ACTING: "#F59E0B",      # Amber
    UIState.CONFIRMING: "#F97316",  # Orange
    UIState.PAUSED: "#8B5CF6",      # Purple
    UIState.STOPPED: "#EF4444",     # Red
}


@dataclass(frozen=True)
class UIStatusSnapshot:
    state: UIState = UIState.IDLE
    detail: str = ""
    gmail_dry_run: bool = True
    using_fallback: bool = False
    session_id: str = ""
    session_title: str = ""
    specialist: str = ""
    confirmation_prompt: str = ""
    audio_level: float = 0.0
    speaking: bool = False


StatusObserver = Callable[[UIStatusSnapshot], None]


class StatusHub:
    """Thread-safe observer hub decoupling voice/agent state from optional UI widgets."""

    def __init__(self, initial: UIStatusSnapshot | None = None) -> None:
        self._lock = threading.Lock()
        self._snapshot = initial or UIStatusSnapshot()
        self._observers: list[StatusObserver] = []

    @property
    def snapshot(self) -> UIStatusSnapshot:
        with self._lock:
            return self._snapshot

    def subscribe(self, observer: StatusObserver) -> None:
        with self._lock:
            if observer not in self._observers:
                self._observers.append(observer)

    def unsubscribe(self, observer: StatusObserver) -> None:
        with self._lock:
            if observer in self._observers:
                self._observers.remove(observer)

    def update(
        self,
        state: UIState | None = None,
        *,
        detail: str | None = None,
        gmail_dry_run: bool | None = None,
        using_fallback: bool | None = None,
        session_id: str | None = None,
        session_title: str | None = None,
        specialist: str | None = None,
        confirmation_prompt: str | None = None,
        audio_level: float | None = None,
        speaking: bool | None = None,
    ) -> UIStatusSnapshot:
        with self._lock:
            current = self._snapshot
            next_snapshot = UIStatusSnapshot(
                state=state if state is not None else current.state,
                detail=detail if detail is not None else current.detail,
                gmail_dry_run=(
                    gmail_dry_run if gmail_dry_run is not None else current.gmail_dry_run
                ),
                using_fallback=(
                    using_fallback if using_fallback is not None else current.using_fallback
                ),
                session_id=session_id if session_id is not None else current.session_id,
                session_title=(
                    session_title if session_title is not None else current.session_title
                ),
                specialist=specialist if specialist is not None else current.specialist,
                confirmation_prompt=(
                    confirmation_prompt
                    if confirmation_prompt is not None
                    else current.confirmation_prompt
                ),
                audio_level=(
                    max(0.0, min(1.0, float(audio_level)))
                    if audio_level is not None
                    else current.audio_level
                ),
                speaking=speaking if speaking is not None else current.speaking,
            )
            self._snapshot = next_snapshot
            observers = list(self._observers)

        for observer in observers:
            try:
                observer(next_snapshot)
            except Exception as exc:  # noqa: BLE001 - UI observer failures must never break voice loop
                print(f"[warn] UI status observer failed ({type(exc).__name__}): {exc}")
        return next_snapshot
