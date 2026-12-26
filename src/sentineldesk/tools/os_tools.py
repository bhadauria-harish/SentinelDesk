import ctypes
import json
import os
import shutil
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
    vision_stub,
]