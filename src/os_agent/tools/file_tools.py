from pathlib import Path
import os
from langchain_core.tools import tool

from os_agent import config


def _resolve_approved_path(folder: str) -> Path:
    """Resolves a folder name or path and ensures it stays inside APPROVED_FOLDERS."""
    raw = folder.strip()
    shortcut_map = {p.name.lower(): p for p in config.APPROVED_FOLDERS}

    if raw.lower() in shortcut_map:
        candidate = shortcut_map[raw.lower()].resolve()
    else:
        candidate = Path(raw).expanduser().resolve()

    for root in config.APPROVED_FOLDERS:
        resolved_root = root.resolve()
        if candidate == resolved_root or resolved_root in candidate.parents:
            return candidate

    allowed_names = ", ".join(p.name for p in config.APPROVED_FOLDERS)
    raise PermissionError(
        f"Access denied: '{folder}' is outside approved folders ({allowed_names})."
    )


@tool
def list_files(folder: str = "Desktop", limit: int = 15) -> str:
    """List files and folders inside an approved directory (Desktop, Documents, or Downloads)."""
    try:
        target = _resolve_approved_path(folder)
    except PermissionError as exc:
        return str(exc)

    if not target.exists() or not target.is_dir():
        return f"Folder '{folder}' does not exist."

    items = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    if not items:
        return f"{target.name} is empty."

    names = [f"{p.name}/" if p.is_dir() else p.name for p in items[:limit]]
    extra = f" and {len(items) - limit} more" if len(items) > limit else ""
    return f"In {target.name}: {', '.join(names)}{extra}."


@tool
def search_files(query: str, folder: str = "Documents", limit: int = 10) -> str:
    """Search for files matching a name or extension (e.g., '.pdf', 'resume') inside an approved folder."""
    try:
        target = _resolve_approved_path(folder)
    except PermissionError as exc:
        return str(exc)

    if not target.exists() or not target.is_dir():
        return f"Folder '{folder}' does not exist."

    needle = query.strip().lower()
    matches: list[str] = []
    for path in target.rglob("*"):
        if path.is_file() and needle in path.name.lower():
            matches.append(str(path.relative_to(target)))
            if len(matches) >= limit:
                break

    if not matches:
        return f"No files matching '{query}' found in {target.name}."
    return f"Found {len(matches)} match(es) in {target.name}: {', '.join(matches)}."


@tool
def create_folder(folder_name: str, parent_folder: str = "Desktop") -> str:
    """Create a new folder inside an approved directory (Desktop, Documents, or Downloads)."""
    try:
        parent = _resolve_approved_path(parent_folder)
        new_dir = _resolve_approved_path(str(parent / folder_name))
    except PermissionError as exc:
        return str(exc)

    if new_dir.exists():
        return f"Folder '{new_dir.name}' already exists in {parent.name}."

    new_dir.mkdir(parents=True, exist_ok=False)
    return f"Created folder '{new_dir.name}' in {parent.name}."

@tool
def open_folder(folder: str = "Downloads") -> str:
    """Open an approved folder (Desktop, Documents, or Downloads) directly in File Explorer."""
    try:
        target = _resolve_approved_path(folder)
    except PermissionError as exc:
        return str(exc)

    if not target.exists() or not target.is_dir():
        return f"Folder '{folder}' does not exist."

    os.startfile(str(target))
    return f"Opened {target.name} in File Explorer."


FILE_TOOLS = [list_files, search_files, create_folder, open_folder]