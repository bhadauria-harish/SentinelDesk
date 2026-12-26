import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from sentineldesk import config
from sentineldesk.tools.coding_fallback import run_langgraph_coding_fallback

_CLOSING_TAG_RE = re.compile(r"</\s*untrusted_code_content\s*>", re.IGNORECASE)
_OPENING_TAG_RE = re.compile(r"<\s*untrusted_code_content\s*>", re.IGNORECASE)

# Hard-blocked secret filenames, suffixes, and directories inside any workspace
_SENSITIVE_DIR_NAMES = {"credentials", ".git", "browser_profile", ".ssh", ".aws"}
_SENSITIVE_FILE_NAMES = {
    ".env",
    "gmail_credentials.json",
    "gmail_token.json",
    "id_rsa",
    "id_ed25519",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
}
_SENSITIVE_EXTENSIONS = {".pem", ".key", ".pfx", ".p12", ".kdbx", ".jks"}
_BATCH_UNSAFE_RE = re.compile(r"[&|^%<>!]")

_VALID_MODES = {"plan", "edit"}
_VALID_AGENTS = {"auto", "agy", "claude", "codex", "fallback"}

_AGENT_LABELS = {
    "agy": "Antigravity CLI (agy)",
    "claude": "Claude Code CLI (claude)",
    "codex": "Codex CLI (codex)",
    "fallback": "LangGraph Scoped Coding Fallback",
}


@dataclass(frozen=True)
class DetectedAgent:
    name: str
    label: str
    executable: str


def _wrap_untrusted_code(text: str) -> str:
    cleaned = _CLOSING_TAG_RE.sub("[removed_close_tag]", text)
    cleaned = _OPENING_TAG_RE.sub("[removed_open_tag]", cleaned)
    return f"<untrusted_code_content>\n{cleaned}\n</untrusted_code_content>"


def _truncate_output(text: str, max_chars: int | None = None) -> str:
    limit = int(max_chars if max_chars is not None else getattr(config, "CODING_MAX_OUTPUT_CHARS", 4000))
    cleaned = str(text or "").strip()
    if len(cleaned) > limit:
        return cleaned[:limit].rstrip() + "\n[...truncated]"
    return cleaned


def _approved_coding_roots() -> list[Path]:
    raw = getattr(config, "CODING_WORKSPACES", None) or (config.BASE_DIR,)
    roots: list[Path] = []
    for item in raw:
        try:
            roots.append(Path(item).expanduser().resolve())
        except OSError:
            continue
    return roots


def _is_sensitive_path(path: Path, workspace_root: Path) -> bool:
    try:
        rel_parts = [p.lower() for p in path.resolve().relative_to(workspace_root.resolve()).parts]
    except ValueError:
        return True

    if any(part in _SENSITIVE_DIR_NAMES for part in rel_parts[:-1]):
        return True

    name = path.name.lower()
    if name in _SENSITIVE_FILE_NAMES or name.startswith(".env."):
        return True
    return path.suffix.lower() in _SENSITIVE_EXTENSIONS


def _resolve_workspace_dir(project_dir: str) -> tuple[bool, Path | None, str]:
    roots = _approved_coding_roots()
    if not roots:
        return False, None, "No CODING_WORKSPACES are configured."

    raw = str(project_dir or "").strip()
    if not raw or raw in {".", "current", "current project", "workspace"}:
        candidate = roots[0]
    else:
        # Allow shorthand matching an approved workspace folder name (e.g., "SentinelDesk")
        matched = next((r for r in roots if r.name.lower() == raw.lower()), None)
        if matched is not None:
            candidate = matched
        else:
            p = Path(raw).expanduser()
            candidate = (roots[0] / p).resolve() if not p.is_absolute() else p.resolve()

    if not any(candidate.is_relative_to(root) for root in roots):
        allowed_str = ", ".join(str(r) for r in roots)
        return False, None, f"Project directory '{raw}' is outside approved CODING_WORKSPACES ({allowed_str})."

    if not candidate.exists() or not candidate.is_dir():
        return False, None, f"Project directory does not exist: '{candidate}'."

    return True, candidate, "Workspace validated."


def validate_code_file_path(file_path: Path, workspace_root: Path | None = None) -> tuple[bool, str]:
    """Ensures a code file lies strictly within an approved workspace and is not a secret file."""
    roots = [workspace_root.resolve()] if workspace_root is not None else _approved_coding_roots()
    if not roots:
        return False, "No CODING_WORKSPACES are configured."

    try:
        resolved = file_path.expanduser().resolve()
    except OSError as exc:
        return False, f"Invalid file path: {exc}"

    matched_root = next((r for r in roots if resolved.is_relative_to(r)), None)
    if matched_root is None:
        return False, f"File '{file_path}' is outside approved coding workspaces."

    if _is_sensitive_path(resolved, matched_root):
        return False, f"Access denied to sensitive file or directory: '{resolved.name}'."

    return True, "File path validated."


def _resolve_code_file(file_path: str, project_root: Path | None = None) -> tuple[bool, Path | None, str]:
    raw = str(file_path or "").strip()
    if not raw:
        return False, None, "file_path is required."

    p = Path(raw).expanduser()
    if not p.is_absolute():
        base = project_root if project_root is not None else (_approved_coding_roots()[0] if _approved_coding_roots() else Path.cwd())
        candidate = (base / p).resolve()
    else:
        candidate = p.resolve()

    ok, reason = validate_code_file_path(candidate, project_root)
    if not ok:
        return False, None, reason
    return True, candidate, "File path validated."


def _find_cli_executable(binary_name: str) -> str | None:
    """Finds an executable via PATH or common Windows user-local install directories."""
    found = shutil.which(binary_name)
    if found:
        return found

    if os.name == "nt":
        local_app_data = Path(os.environ.get("LOCALAPPDATA", ""))
        user_profile = Path.home()
        extra_dirs = [
            local_app_data / "agy" / "bin",  # Official Windows Antigravity CLI location
            local_app_data / "Programs" / "Antigravity" / "bin",
            local_app_data / "Programs" / "antigravity" / "bin",
            user_profile / ".local" / "bin",
            user_profile / ".antigravity" / "bin",
        ]
        for folder in extra_dirs:
            for ext in (".exe", ".cmd", ".bat"):
                cand = folder / f"{binary_name}{ext}"
                if cand.is_file():
                    return str(cand)
    return None


def find_available_coding_agents() -> list[DetectedAgent]:
    priority = getattr(config, "CODING_AGENT_PRIORITY", ("agy", "claude", "codex"))
    detected: list[DetectedAgent] = []
    for name in priority:
        exe = _find_cli_executable(name)
        if exe:
            detected.append(
                DetectedAgent(
                    name=name,
                    label=_AGENT_LABELS.get(name, name),
                    executable=exe,
                )
            )
    return detected


def _select_backend(preferred_agent: str = "auto") -> DetectedAgent | None:
    pref = str(preferred_agent or "auto").strip().lower()
    if pref == "fallback":
        return None
    available = find_available_coding_agents()
    if pref == "auto":
        return available[0] if available else None
    return next((a for a in available if a.name == pref), None)


def _build_external_argv(
    agent: DetectedAgent,
    *,
    prompt: str,
    project_path: Path,
    mode: str,
) -> list[str]:
    """
    Constructs a strict argv list (never shell=True, never --dangerously-skip-permissions).
    """
    if agent.name == "agy":
        agy_mode = "accept-edits" if mode == "edit" else "plan"
        return [
            agent.executable,
            "-p",
            prompt,
            "--project",
            str(project_path),
            "--mode",
            agy_mode,
            "--sandbox",
            "--output-format",
            "json",
        ]

    if agent.name == "claude":
        perm_mode = "acceptEdits" if mode == "edit" else "plan"
        return [
            agent.executable,
            "-p",
            prompt,
            "--permission-mode",
            perm_mode,
            "--output-format",
            "json",
        ]

    if agent.name == "codex":
        sandbox = "workspace-write" if mode == "edit" else "read-only"
        return [
            agent.executable,
            "exec",
            "--sandbox",
            sandbox,
            prompt,
        ]

    raise ValueError(f"Unsupported external coding agent: '{agent.name}'.")


def _parse_external_output(stdout: str, stderr: str) -> str:
    text = (stdout or "").strip()
    if text:
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                for key in ("response", "result", "message", "output", "text"):
                    val = payload.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        except json.JSONDecodeError:
            pass
        return text
    return (stderr or "").strip() or "(coding agent returned no output)"


def _run_external_agent_process(
    argv: list[str],
    *,
    cwd: Path,
    timeout_s: float,
) -> subprocess.CompletedProcess:
    exe_suffix = Path(argv[0]).suffix.lower()
    if exe_suffix in {".cmd", ".bat"}:
        for arg in argv[1:]:
            if "\n" in arg or "\r" in arg or _BATCH_UNSAFE_RE.search(arg):
                raise ValueError(
                    "Refused to pass shell metacharacters or newlines to a .cmd/.bat shim. "
                    "Install the native .exe binary or use the LangGraph fallback."
                )

    try:
        return subprocess.run(
            argv,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            shell=False,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        # Map cleanly to TimeoutError so graph.py marks execution UNKNOWN (no blind retry)
        raise TimeoutError(
            f"Coding agent timed out after {timeout_s:.0f}s in '{cwd.name}'."
        ) from exc


def inspect_coding_action_risk(tool_name: str, args: dict[str, Any]) -> tuple[str, str]:
    """
    Returns ('auto' | 'approval' | 'dual_approval' | 'blocked', reason).
    Called by policy/permissions.py so workspace & secret boundaries are enforced before execution.
    """
    if tool_name == "detect_coding_agents":
        return "auto", "Read-only detection of installed coding agents."

    if tool_name == "read_code_file":
        ok, _path, reason = _resolve_code_file(str(args.get("file_path", "")))
        if not ok:
            return "blocked", reason
        return "auto", "Read-only access to approved workspace file."

    if tool_name == "dispatch_coding_task":
        task = str(args.get("task", "")).strip()
        if not task:
            return "blocked", "Coding task description cannot be empty."

        mode = str(args.get("mode", "plan")).strip().lower()
        if mode not in _VALID_MODES:
            return "blocked", f"Invalid coding mode '{mode}'. Must be 'plan' or 'edit'."

        pref = str(args.get("preferred_agent", "auto")).strip().lower()
        if pref not in _VALID_AGENTS:
            return "blocked", f"Unsupported preferred_agent '{pref}'."

        ok_dir, project_path, dir_reason = _resolve_workspace_dir(str(args.get("project_dir", ".")))
        if not ok_dir or project_path is None:
            return "blocked", dir_reason

        target_raw = str(args.get("target_file", "")).strip()
        if target_raw:
            ok_file, _tf, file_reason = _resolve_code_file(target_raw, project_root=project_path)
            if not ok_file:
                return "blocked", file_reason

        if mode == "edit":
            return (
                "dual_approval",
                f"Code edit task in '{project_path.name}' requires confirmation.",
            )
        return (
            "approval",
            f"Coding task (plan mode) in '{project_path.name}' requires confirmation.",
        )

    return "blocked", f"Unknown coding tool: '{tool_name}'."


def describe_coding_target(tool_name: str, args: dict[str, Any]) -> str | None:
    """Formats a clear spoken confirmation prompt naming backend, mode, project, and target file."""
    if tool_name != "dispatch_coding_task":
        return None

    mode = str(args.get("mode", "plan")).strip().lower()
    pref = str(args.get("preferred_agent", "auto")).strip().lower()
    selected = _select_backend(pref)
    backend_name = selected.label if selected else _AGENT_LABELS["fallback"]

    ok_dir, project_path, _ = _resolve_workspace_dir(str(args.get("project_dir", ".")))
    proj_label = project_path.name if (ok_dir and project_path) else str(args.get("project_dir", "."))

    target_file = str(args.get("target_file", "")).strip()
    file_part = f" targeting '{target_file}'" if target_file else ""
    mode_desc = "EDIT files in" if mode == "edit" else "analyze and plan in"

    return (
        f"Confirm running {backend_name} to {mode_desc} '{proj_label}'{file_part}? "
        "Say confirm or cancel."
    )


@tool
def detect_coding_agents() -> str:
    """Check which external coding agent CLIs (such as Antigravity 'agy') are installed, plus approved coding workspaces."""
    agents = find_available_coding_agents()
    roots = _approved_coding_roots()
    root_lines = "\n".join(f"- {r}" for r in roots) or "- (none)"

    if agents:
        agent_lines = "\n".join(f"- {a.label}: {a.executable}" for a in agents)
        return (
            f"Detected coding agents (priority order):\n{agent_lines}\n"
            f"Default backend: {agents[0].label}\n"
            f"Approved coding workspaces:\n{root_lines}"
        )

    return (
        "No external coding agent CLI (agy, claude, codex) was found on PATH.\n"
        f"Default backend: {_AGENT_LABELS['fallback']}\n"
        f"Approved coding workspaces:\n{root_lines}"
    )


@tool
def read_code_file(file_path: str, start_line: int = 1, end_line: int = 120) -> str:
    """Return a numbered line slice (e.g., lines 1 to 50; max 200 lines) from a file inside an approved coding workspace."""
    ok, resolved, reason = _resolve_code_file(file_path)
    if not ok or resolved is None:
        return f"Access denied: {reason}"
    if not resolved.is_file():
        return f"File not found: '{file_path}'."

    try:
        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Could not read file: {exc}"

    start = max(1, int(start_line))
    max_span = int(getattr(config, "CODING_MAX_READ_LINES", 200))
    end = min(len(lines), max(start, int(end_line)), start + max_span - 1)
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
    body = _truncate_output(
        "\n".join(numbered),
        max_chars=int(getattr(config, "CODING_MAX_READ_CHARS", 6000)),
    )
    rendered = f"File: {resolved}\nLines: {start}-{end} of {len(lines)}\n\n{body}"
    return _wrap_untrusted_code(rendered)


@tool
def dispatch_coding_task(
    task: str,
    project_dir: str = ".",
    mode: str = "plan",
    target_file: str = "",
    preferred_agent: str = "auto",
) -> str:
    """Run a coding agent (Antigravity 'agy' preferred, or scoped LangGraph fallback) to analyze, review, audit, debug, suggest improvements, plan, refactor, or edit code inside an approved workspace. The agent reads and finds workspace files itself (target_file is optional). Use mode='plan' for read-only analysis, reviews, or plan-mode tasks, and mode='edit' only when asked to modify code."""
    clean_mode = str(mode or "plan").strip().lower()
    if clean_mode not in _VALID_MODES:
        return f"Invalid mode '{mode}'. Use 'plan' or 'edit'."

    ok_dir, project_path, dir_reason = _resolve_workspace_dir(project_dir)
    if not ok_dir or project_path is None:
        return f"Blocked: {dir_reason}"

    resolved_target: Path | None = None
    if target_file.strip():
        ok_file, resolved_target, file_reason = _resolve_code_file(
            target_file, project_root=project_path
        )
        if not ok_file:
            return f"Blocked: {file_reason}"

    selected = _select_backend(preferred_agent)
    if preferred_agent.strip().lower() not in {"auto", "fallback"} and selected is None:
        return (
            f"Requested coding agent '{preferred_agent}' is not installed. "
            "Use preferred_agent='auto' or 'fallback'."
        )

    # Path A: Delegate to detected external coding agent CLI (Antigravity first)
    if selected is not None:
        target_clause = ""
        if resolved_target is not None:
            rel_target = resolved_target.relative_to(project_path)
            target_clause = f"\nFocus file: {rel_target}"
        full_prompt = (
            f"{task.strip()}{target_clause}\n\n"
            "Constraints: stay strictly inside the project directory and never read or modify .env, credentials, or private keys."
        )
        argv = _build_external_argv(
            selected,
            prompt=full_prompt,
            project_path=project_path,
            mode=clean_mode,
        )
        timeout_s = float(getattr(config, "CODING_TIMEOUT_S", 120.0))
        try:
            proc = _run_external_agent_process(argv, cwd=project_path, timeout_s=timeout_s)
        except ValueError as exc:
            return f"Blocked: {exc}"

        parsed = _parse_external_output(proc.stdout, proc.stderr)
        header = f"Backend: {selected.label} | Mode: {clean_mode} | Project: {project_path.name} | Exit: {proc.returncode}"
        if proc.returncode != 0:
            auth_hint = ""
            if "auth" in parsed.lower() or "login" in parsed.lower():
                auth_hint = f"\nHint: Run `{selected.name}` interactively once to authenticate."
            return _wrap_untrusted_code(f"{header}\nError: {_truncate_output(parsed)}{auth_hint}")

        return _wrap_untrusted_code(f"{header}\n\n{_truncate_output(parsed)}")

    # Path B: Scoped LangGraph coding fallback (no external agent found)
    output = run_langgraph_coding_fallback(
        task=task.strip(),
        project_dir=project_path,
        mode=clean_mode,
        target_file=resolved_target,
        validate_file_fn=validate_code_file_path,
    )
    header = f"Backend: {_AGENT_LABELS['fallback']} | Mode: {clean_mode} | Project: {project_path.name}"
    return _wrap_untrusted_code(f"{header}\n\n{_truncate_output(output)}")


CODING_TOOLS = [detect_coding_agents, read_code_file, dispatch_coding_task]