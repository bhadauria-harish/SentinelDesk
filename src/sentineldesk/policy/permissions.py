from dataclasses import dataclass
from enum import Enum
from typing import Any
from urllib.parse import urlparse

from sentineldesk.tools.browser_tools import inspect_browser_action_risk
from sentineldesk.tools.coding_tools import inspect_coding_action_risk


class PermissionLevel(str, Enum):
    AUTO = "AUTO"
    APPROVAL = "APPROVAL"
    DUAL_APPROVAL = "DUAL_APPROVAL"
    BLOCKED = "BLOCKED"


# Single source of truth for tool permissions. Undeclared tools default to BLOCKED.
TOOL_PERMISSIONS: dict[str, PermissionLevel] = {
    # Layer 1: Safe OS & Media
    "open_application": PermissionLevel.AUTO,
    "open_url": PermissionLevel.AUTO,
    "get_system_status": PermissionLevel.AUTO,
    "set_system_volume": PermissionLevel.AUTO,
    "media_control": PermissionLevel.AUTO,
    "scroll_active_window": PermissionLevel.AUTO,
    # Layer 1: Local Files (approved folders only)
    "list_files": PermissionLevel.AUTO,
    "search_files": PermissionLevel.AUTO,
    "create_folder": PermissionLevel.AUTO,
    "create_file": PermissionLevel.AUTO,
    "move_file": PermissionLevel.APPROVAL,
    "open_folder": PermissionLevel.AUTO,
    # Layer 1: Connected & Irreversible
    "check_unread_emails": PermissionLevel.AUTO,
    "read_email": PermissionLevel.AUTO,
    "draft_email": PermissionLevel.AUTO,
    "send_email": PermissionLevel.DUAL_APPROVAL,
    "install_app": PermissionLevel.DUAL_APPROVAL,
    "create_plan": PermissionLevel.AUTO,
    # Layer 2: Persistent Web Automation (DOM-backed escalation in evaluate_policy)
    "web_navigate": PermissionLevel.AUTO,
    "web_snapshot": PermissionLevel.AUTO,
    "web_click": PermissionLevel.AUTO,
    "web_type": PermissionLevel.AUTO,
    "web_scroll": PermissionLevel.AUTO,
    "web_open_item": PermissionLevel.AUTO,
    # Layer 2: Coding Dispatcher & Scoped Fallback (workspace/mode checks in evaluate_policy)
    "detect_coding_agents": PermissionLevel.AUTO,
    "read_code_file": PermissionLevel.AUTO,
    "dispatch_coding_task": PermissionLevel.APPROVAL,
    # Fallback
    "vision_stub": PermissionLevel.AUTO,
}

# Explicit default-deny manifest for namespaced MCP tools (<server>_<tool>).
# Any MCP tool NOT listed here evaluates strictly to PermissionLevel.BLOCKED.
MCP_TOOL_PERMISSIONS: dict[str, PermissionLevel] = {
    # Read-only tools
    "github_get_me": PermissionLevel.AUTO,
    "github_search_repositories": PermissionLevel.AUTO,
    "github_list_commits": PermissionLevel.AUTO,
    "github_get_file_contents": PermissionLevel.AUTO,
    "github_list_issues": PermissionLevel.AUTO,

    # Write/side-effect tools (require voice confirmation)
    "github_create_issue": PermissionLevel.APPROVAL,
    "github_merge_pull_request": PermissionLevel.DUAL_APPROVAL,
}

SAFE_URL_SCHEMES = {"http", "https"}


@dataclass(frozen=True)
class PolicyDecision:
    tool_name: str
    level: PermissionLevel
    allowed: bool
    requires_confirmation: bool
    reason: str


def register_mcp_tool_policy(tool_name: str, level: PermissionLevel) -> None:
    """Explicitly assigns a permission level to a namespaced MCP tool."""
    clean = str(tool_name or "").strip()
    if not clean:
        raise ValueError("MCP tool name must be non-empty.")
    if clean in TOOL_PERMISSIONS:
        raise ValueError(f"Cannot override built-in tool policy for '{clean}'.")
    MCP_TOOL_PERMISSIONS[clean] = level


def is_mcp_tool(tool_name: str) -> bool:
    """Returns True if `tool_name` is registered in the MCP policy manifest."""
    return tool_name in MCP_TOOL_PERMISSIONS


def evaluate_policy(tool_name: str, args: dict[str, Any] | None = None) -> PolicyDecision:
    """Evaluates a tool call and returns its effective permission level."""
    args = args or {}
    base_level = TOOL_PERMISSIONS.get(
        tool_name,
        MCP_TOOL_PERMISSIONS.get(tool_name, PermissionLevel.BLOCKED),
    )

    if base_level == PermissionLevel.BLOCKED:
        return PolicyDecision(
            tool_name=tool_name,
            level=PermissionLevel.BLOCKED,
            allowed=False,
            requires_confirmation=False,
            reason=f"Tool '{tool_name}' is not declared or is explicitly blocked.",
        )

    # Argument-level escalation: block unsafe URL schemes (e.g., file://, javascript:) or empty hosts
    if tool_name == "open_url":
        url = str(args.get("url", "")).strip()
        parsed = urlparse(url)
        scheme = parsed.scheme.lower()
        if scheme not in SAFE_URL_SCHEMES or not parsed.netloc:
            return PolicyDecision(
                tool_name=tool_name,
                level=PermissionLevel.BLOCKED,
                allowed=False,
                requires_confirmation=False,
                reason=f"Blocked unsafe or invalid URL: '{url or 'missing'}'.",
            )

    # DOM-backed browser policy: block sensitive/file-upload fields and escalate write/submit actions
    if tool_name in {
        "web_navigate",
        "web_snapshot",
        "web_click",
        "web_type",
        "web_scroll",
        "web_open_item",
    }:
        verdict, reason = inspect_browser_action_risk(tool_name, args)
        if verdict == "blocked":
            return PolicyDecision(
                tool_name=tool_name,
                level=PermissionLevel.BLOCKED,
                allowed=False,
                requires_confirmation=False,
                reason=reason,
            )
        if verdict == "approval":
            return PolicyDecision(
                tool_name=tool_name,
                level=PermissionLevel.APPROVAL,
                allowed=True,
                requires_confirmation=True,
                reason=reason,
            )
        
    # Coding workspace/secret policy: block outside workspaces/secrets, escalate edits to DUAL_APPROVAL
    if tool_name in {"detect_coding_agents", "read_code_file", "dispatch_coding_task"}:
        verdict, reason = inspect_coding_action_risk(tool_name, args)
        if verdict == "blocked":
            return PolicyDecision(
                tool_name=tool_name,
                level=PermissionLevel.BLOCKED,
                allowed=False,
                requires_confirmation=False,
                reason=reason,
            )
        if verdict == "dual_approval":
            return PolicyDecision(
                tool_name=tool_name,
                level=PermissionLevel.DUAL_APPROVAL,
                allowed=True,
                requires_confirmation=True,
                reason=reason,
            )
        if verdict == "approval":
            return PolicyDecision(
                tool_name=tool_name,
                level=PermissionLevel.APPROVAL,
                allowed=True,
                requires_confirmation=True,
                reason=reason,
            )

    requires_confirm = base_level in {PermissionLevel.APPROVAL, PermissionLevel.DUAL_APPROVAL}
    return PolicyDecision(
        tool_name=tool_name,
        level=base_level,
        allowed=True,
        requires_confirmation=requires_confirm,
        reason="Allowed by policy." if not requires_confirm else f"Requires {base_level.value}.",
    )