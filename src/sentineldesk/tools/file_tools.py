import os
from pathlib import Path

from langchain_core.tools import tool

from sentineldesk import config
from sentineldesk.tools.fuzzy import resolve_folder_name

_ALLOWED_CREATE_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".yaml", ".yml", ".py", ".log"}
_MAX_CREATE_FILE_CHARS = 50_000


def _is_path_like(raw: str) -> bool:
    return any(tok in raw for tok in ("/", "\\", ":", ".."))


def _resolve_approved_path(folder: str) -> Path:
    """Resolves a folder name or path and ensures it stays inside APPROVED_FOLDERS."""
    raw = folder.strip()
    shortcut_map = {p.name.lower(): p for p in config.APPROVED_FOLDERS}

    if raw.lower() in shortcut_map:
        candidate = shortcut_map[raw.lower()].resolve()
    elif raw and not _is_path_like(raw):
        match = resolve_folder_name(raw, config.APPROVED_FOLDERS)
        if match.match_type == "ambiguous":
            options = " or ".join(c.title() for c in match.candidates[:3])
            raise PermissionError(f"Ambiguous folder '{folder}'. Did you mean {options}?")
        if match.resolved is not None and match.resolved in shortcut_map:
            candidate = shortcut_map[match.resolved].resolve()
        else:
            candidate = Path(raw).expanduser().resolve()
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

    max_items = max(1, limit)
    try:
        items = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError as exc:
        return f"Could not list {target.name}: {exc}"

    if not items:
        return f"{target.name} is empty."

    names = [f"{p.name}/" if p.is_dir() else p.name for p in items[:max_items]]
    extra = f" and {len(items) - max_items} more" if len(items) > max_items else ""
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

    max_items = max(1, limit)
    needle = query.strip().lower()
    matches: list[str] = []
    for root, _, files in os.walk(target, onerror=lambda _err: None):
        root_path = Path(root)
        for filename in files:
            if needle in filename.lower():
                matches.append(str((root_path / filename).relative_to(target)))
                if len(matches) >= max_items:
                    break
        if len(matches) >= max_items:
            break

    if not matches:
        return f"No files matching '{query}' found in {target.name}."
    return f"Found {len(matches)} match(es) in {target.name}: {', '.join(matches)}."


@tool
def create_folder(folder_name: str, parent_folder: str = "Desktop") -> str:
    """Create a new folder inside an approved directory (Desktop, Documents, or Downloads)."""
    cleaned_name = folder_name.strip()
    if not cleaned_name or cleaned_name == ".":
        return "Please provide a valid folder name."

    try:
        parent = _resolve_approved_path(parent_folder)
        new_dir = _resolve_approved_path(str(parent / cleaned_name))
    except PermissionError as exc:
        return str(exc)

    if new_dir == parent:
        return "Please provide a valid subfolder name."

    if new_dir.exists():
        return f"Folder '{new_dir.name}' already exists in {parent.name}."

    try:
        new_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        return f"Could not create folder '{cleaned_name}': {exc}"
    return f"Created folder '{new_dir.name}' in {parent.name}."

@tool
def create_file(filename: str, folder: str = "Desktop", content: str = "") -> str:
    """Create a new text, markdown, or code file (e.g., notes.md) inside an approved folder (Desktop, Documents, or Downloads). Never overwrites existing files."""
    clean_name = filename.strip()
    if not clean_name or clean_name in {".", ".."} or any(sep in clean_name for sep in ("/", "\\", ":")):
        return f"Access denied: invalid filename '{filename}'."

    suffix = Path(clean_name).suffix.lower()
    if suffix not in _ALLOWED_CREATE_EXTENSIONS:
        allowed = ", ".join(sorted(_ALLOWED_CREATE_EXTENSIONS))
        return f"Access denied: extension '{suffix or '(none)'}' is not allowed. Supported: {allowed}."

    if len(content) > _MAX_CREATE_FILE_CHARS:
        return f"Content exceeds maximum allowed size ({_MAX_CREATE_FILE_CHARS} characters)."

    try:
        target_dir = _resolve_approved_path(folder)
        target_file = _resolve_approved_path(str(target_dir / clean_name))
    except PermissionError as exc:
        return str(exc)

    if not target_dir.exists() or not target_dir.is_dir():
        return f"Folder '{folder}' does not exist."

    if target_file.parent != target_dir:
        return f"Access denied: '{filename}' escapes approved folder."

    try:
        with target_file.open("x", encoding="utf-8") as f:
            f.write(content)
    except FileExistsError:
        return f"File '{target_file.name}' already exists in {target_dir.name} and was not overwritten."
    except OSError as exc:
        return f"Could not create file '{clean_name}': {exc}"

    return f"Created file '{target_file.name}' in {target_dir.name}."


@tool
def open_folder(folder: str = "Downloads") -> str:
    """Open an approved folder (Desktop, Documents, or Downloads) directly in File Explorer."""
    try:
        target = _resolve_approved_path(folder)
    except PermissionError as exc:
        return str(exc)

    if not target.exists() or not target.is_dir():
        return f"Folder '{folder}' does not exist."

    try:
        os.startfile(str(target))
    except OSError as exc:
        return f"Could not open {target.name}: {exc}"
    return f"Opened {target.name} in File Explorer."


FILE_TOOLS = [list_files, search_files, create_folder, create_file, open_folder]