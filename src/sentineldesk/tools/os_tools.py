import ctypes
import json
import os
import shutil
import sys
import webbrowser
from datetime import UTC, datetime
from urllib.parse import urlparse

import comtypes
import psutil
from langchain_core.tools import tool
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

from sentineldesk import config
from sentineldesk.tools.fuzzy import resolve_app_name

# Curated Windows app registry (name -> executable or URI)
# Curated Windows app registry (name -> executable or URI)
APP_REGISTRY: dict[str, str] = {
    "calculator": "calc.exe",
    "notepad": "notepad.exe",
    "paint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "settings": "ms-settings:",
    "task manager": "taskmgr.exe",
    "chrome": "chrome",
    "edge": "msedge",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "spotify": "spotify",
    "whatsapp": "whatsapp:",
    "whats app": "whatsapp:",
}

# Windows virtual-key codes for media control (no extra dependencies)
MEDIA_VK_CODES: dict[str, int] = {
    "play_pause": 0xB3,
    "pause": 0xB3,
    "play": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "mute": 0xAD,
}


@tool
def open_application(app_name: str) -> str:
    """Open a supported Windows application (e.g., Calculator, Notepad, VS Code, Chrome, Spotify, WhatsApp, Explorer, Settings)."""
    match = resolve_app_name(app_name, APP_REGISTRY)
    if match.match_type == "ambiguous":
        options = " or ".join(c.title() for c in match.candidates[:3])
        return f"Did you mean {options}? Please clarify which app to open."
    if match.resolved is None:
        return f"I don't have '{app_name}' configured yet."

    canonical = match.resolved
    target = APP_REGISTRY[canonical]
    display_name = canonical.title() if match.match_type in {"alias", "fuzzy"} else app_name

    try:
        exe = shutil.which(target) or target
        os.startfile(exe)
        if match.match_type in {"alias", "fuzzy"}:
            return f"Opened {display_name} (matched from '{app_name}')."
        return f"Opened {app_name}."
    except FileNotFoundError:
        return f"Could not find {display_name} installed on this PC."
    except (OSError, ValueError) as exc:
        return f"Failed to open {display_name}: {exc}"


@tool
def open_url(url: str) -> str:
    """Open a safe http or https website URL in the default browser. Do NOT use this as a workaround to search or play content inside a desktop app (such as Spotify)."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Blocked unsafe or invalid URL: '{cleaned}'.")
    webbrowser.open(cleaned)
    return f"Opened {cleaned}."


@tool
def get_system_status() -> str:
    """Get current CPU usage, RAM usage, and battery percentage."""
    cpu = psutil.cpu_percent(interval=0.4)
    mem = psutil.virtual_memory()
    parts = [
        f"CPU is at {cpu:.0f} percent",
        f"RAM is at {mem.percent:.0f} percent ({mem.used / (1024**3):.1f} of {mem.total / (1024**3):.1f} GB used)",
    ]
    battery = psutil.sensors_battery()
    if battery is not None:
        status = "charging" if battery.power_plugged else "on battery"
        parts.append(f"battery is at {battery.percent:.0f} percent and {status}")
    return ", ".join(parts) + "."


@tool
def set_system_volume(level: int) -> str:
    """Set Windows master speaker volume to an explicit percentage between 0 and 100. Do NOT call this if the user did not specify a target level (e.g., 'turn it up a bit')."""
    clamped = max(0, min(100, int(level)))
    comtypes.CoInitialize()
    try:
        devices = AudioUtilities.GetSpeakers()
        if hasattr(devices, "EndpointVolume"):
            volume = devices.EndpointVolume
        else:
            interface = devices.Activate(IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
            volume = ctypes.cast(interface, ctypes.POINTER(IAudioEndpointVolume))
        volume.SetMasterVolumeLevelScalar(clamped / 100.0, None)
        return f"Volume set to {clamped} percent."
    finally:
        comtypes.CoUninitialize()


@tool
def media_control(action: str) -> str:
    """Control system media playback. Valid actions: play, pause, play_pause, next, previous, stop, mute."""
    vk = MEDIA_VK_CODES.get(action.strip().lower())
    if vk is None:
        return f"Unsupported media action: {action}."

    user32 = ctypes.windll.user32
    KEYEVENTF_KEYUP = 0x0002
    user32.keybd_event(vk, 0, 0, 0)
    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
    return f"Executed media {action}."


_SCROLL_DELTAS: dict[str, int] = {
    "small": 240,
    "medium": 600,
    "large": 1200,
}

_INPUT_MOUSE = 0
_MOUSEEVENTF_WHEEL = 0x0800


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]


def _send_win32_wheel_scroll(direction: str, amount: str) -> None:
    """Sends a bounded vertical mouse-wheel event (zero cursor move, zero clicks)."""
    if sys.platform != "win32":
        raise RuntimeError("Win32 wheel scrolling is only supported on Windows.")
    magnitude = _SCROLL_DELTAS[amount]
    delta = -magnitude if direction == "down" else magnitude
    # mouseData is unsigned DWORD carrying signed wheel delta in two's complement
    wheel_data = ctypes.c_ulong(delta & 0xFFFFFFFF)
    inp = _INPUT(
        type=_INPUT_MOUSE,
        union=_INPUT_UNION(
            mi=_MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=wheel_data.value,
                dwFlags=_MOUSEEVENTF_WHEEL,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    sent = ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
    if sent != 1:
        raise RuntimeError("SendInput failed to deliver wheel scroll event.")


@tool
def scroll_active_window(direction: str = "down", amount: str = "medium") -> str:
    """Scroll the active foreground window vertically (direction: 'down'|'up', amount: 'small'|'medium'|'large'). Delegates to Playwright when the managed browser tab is foregrounded."""
    clean_dir = str(direction or "").strip().lower()
    clean_amt = str(amount or "").strip().lower()
    if clean_dir not in {"down", "up"}:
        return f"Invalid direction '{direction}'. Use 'down' or 'up'."
    if clean_amt not in _SCROLL_DELTAS:
        return f"Invalid amount '{amount}'. Use 'small', 'medium', or 'large'."

    from sentineldesk.context.workstation import get_foreground_window_info
    from sentineldesk.tools import browser_tools

    fg_title, fg_proc = get_foreground_window_info()
    pw_ctx = browser_tools.get_active_browser_context()

    pw_title = str(pw_ctx.get("title", "")).strip().lower()
    fg_title_l = fg_title.strip().lower()
    fg_proc_l = fg_proc.strip().lower()
    pw_is_foreground = bool(pw_ctx.get("active")) and (
        ("chromium" in fg_proc_l)
        or (pw_title and pw_title != "(untitled)" and pw_title in fg_title_l)
    )

    if pw_is_foreground:
        return browser_tools.web_scroll.invoke({"direction": clean_dir})

    _send_win32_wheel_scroll(clean_dir, clean_amt)
    target_label = fg_title or fg_proc or "the active window"
    return f"Scrolled {clean_dir} ({clean_amt}) in {target_label}."


@tool
def vision_stub(command: str, reason: str) -> str:
    """Fallback ONLY when a request is specific and clear, yet no API, OS, or UI shortcut tool supports it (e.g., in-app Spotify playback, clicking screen UI, shutdown, shell scripts). Do NOT use for vague or ambiguous requests."""
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "command": command[:200],
        "reason": reason[:200],
    }
    with config.VISION_GAPS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return "Need vision model."


OS_TOOLS = [
    open_application,
    open_url,
    get_system_status,
    set_system_volume,
    media_control,
    scroll_active_window,
    vision_stub,
]