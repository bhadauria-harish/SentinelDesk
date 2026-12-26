from dataclasses import dataclass
from enum import Enum

from sentineldesk.ui.state import UIState, UIStatusSnapshot

SPECIALIST_BADGES: dict[str, str] = {
    "system": "SYS",
    "web": "WEB",
    "comms": "COMMS",
    "dev": "DEV",
    "multi": "MULTI",
    "direct": "CHAT",
}

MAX_DRAWER_SESSIONS = 8


class IslandMode(str, Enum):
    COMPACT = "COMPACT"
    HOVER_ACTIONS = "HOVER_ACTIONS"
    LISTENING = "LISTENING"
    ACTING = "ACTING"
    SPEAKING = "SPEAKING"
    CONFIRMING = "CONFIRMING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    SESSIONS_DRAWER = "SESSIONS_DRAWER"


@dataclass(frozen=True)
class IslandLayoutSpec:
    mode: IslandMode
    width: int
    height: int
    corner_radius: int
    accent_color: str
    border_color: str = "#262B36"


MODE_SPECS: dict[IslandMode, IslandLayoutSpec] = {
    IslandMode.COMPACT: IslandLayoutSpec(
        mode=IslandMode.COMPACT,
        width=128,
        height=24,
        corner_radius=12,
        accent_color="#64748B",  # Slate
    ),
    IslandMode.HOVER_ACTIONS: IslandLayoutSpec(
        mode=IslandMode.HOVER_ACTIONS,
        width=236,
        height=30,
        corner_radius=15,
        accent_color="#3B82F6",  # Blue
    ),
    IslandMode.LISTENING: IslandLayoutSpec(
        mode=IslandMode.LISTENING,
        width=210,
        height=32,
        corner_radius=16,
        accent_color="#3B82F6",  # Blue
    ),
    IslandMode.ACTING: IslandLayoutSpec(
        mode=IslandMode.ACTING,
        width=256,
        height=34,
        corner_radius=17,
        accent_color="#F59E0B",  # Amber
    ),
    IslandMode.SPEAKING: IslandLayoutSpec(
        mode=IslandMode.SPEAKING,
        width=256,
        height=34,
        corner_radius=17,
        accent_color="#06B6D4",  # Cyan
    ),
    IslandMode.CONFIRMING: IslandLayoutSpec(
        mode=IslandMode.CONFIRMING,
        width=320,
        height=84,
        corner_radius=18,
        accent_color="#F97316",  # Orange
        border_color="#F97316",
    ),
    IslandMode.PAUSED: IslandLayoutSpec(
        mode=IslandMode.PAUSED,
        width=164,
        height=28,
        corner_radius=14,
        accent_color="#8B5CF6",  # Purple
    ),
    IslandMode.STOPPED: IslandLayoutSpec(
        mode=IslandMode.STOPPED,
        width=164,
        height=28,
        corner_radius=14,
        accent_color="#EF4444",  # Red
    ),
    IslandMode.SESSIONS_DRAWER: IslandLayoutSpec(
        mode=IslandMode.SESSIONS_DRAWER,
        width=280,
        height=186,
        corner_radius=18,
        accent_color="#3B82F6",  # Blue
    ),
}


def format_specialist_badge(specialist: str) -> str:
    """Maps an internal specialist domain key to a compact uppercase badge label."""
    key = str(specialist or "").strip().lower()
    return SPECIALIST_BADGES.get(key, key.upper()[:6] if key else "")


def truncate_text(text: str, max_chars: int) -> str:
    """Truncates single-line UI text cleanly with an ellipsis."""
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def resolve_island_mode(
    snapshot: UIStatusSnapshot,
    *,
    hovered: bool = False,
    drawer_open: bool = False,
) -> IslandMode:
    """Determines the active Dynamic Island visual mode from state and UI interaction flags."""
    # Confirmation safety prompts always take priority over drawer or hover states.
    if snapshot.state == UIState.CONFIRMING:
        return IslandMode.CONFIRMING
    if drawer_open:
        return IslandMode.SESSIONS_DRAWER
    if snapshot.state == UIState.LISTENING:
        return IslandMode.LISTENING
    if snapshot.state == UIState.ACTING:
        return IslandMode.SPEAKING if snapshot.speaking else IslandMode.ACTING
    if snapshot.state == UIState.PAUSED:
        return IslandMode.PAUSED
    if snapshot.state == UIState.STOPPED:
        return IslandMode.STOPPED
    if hovered:
        return IslandMode.HOVER_ACTIONS
    return IslandMode.COMPACT


def get_layout_spec(
    snapshot: UIStatusSnapshot,
    *,
    hovered: bool = False,
    drawer_open: bool = False,
) -> IslandLayoutSpec:
    """Returns the target layout specification for the given snapshot and interaction state."""
    mode = resolve_island_mode(snapshot, hovered=hovered, drawer_open=drawer_open)
    return MODE_SPECS[mode]


def compute_centered_geometry(
    screen_x: int,
    screen_y: int,
    screen_w: int,
    top_margin: int,
    target_w: int,
    target_h: int,
) -> tuple[int, int, int, int]:
    """Returns (x, y, width, height) horizontally centered near the top of the screen."""
    x = int(screen_x + (screen_w - target_w) // 2)
    y = int(screen_y + max(0, top_margin))
    return (x, y, int(target_w), int(target_h))
