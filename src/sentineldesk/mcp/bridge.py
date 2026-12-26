import argparse
import asyncio
import concurrent.futures
import json
import re
import threading
from collections.abc import Iterable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from sentineldesk import config
from sentineldesk.mcp.config_loader import load_mcp_connections
from sentineldesk.policy.permissions import (
    MCP_TOOL_PERMISSIONS,
    PermissionLevel,
    evaluate_policy,
)

_CLOSING_TAG_RE = re.compile(r"</\s*untrusted_mcp_content\s*>", re.IGNORECASE)
_OPENING_TAG_RE = re.compile(r"<\s*untrusted_mcp_content\b[^>]*>", re.IGNORECASE)

_MCP_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgsk_[A-Za-z0-9_-]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+\S+"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\bya29\.[A-Za-z0-9._-]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bghp_[A-Za-z0-9]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]+\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_TOKEN]"),
)


def _scrub_mcp_text(text: str) -> str:
    cleaned = text
    for pattern, replacement in _MCP_SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = _CLOSING_TAG_RE.sub("[removed_close_tag]", cleaned)
    cleaned = _OPENING_TAG_RE.sub("[removed_open_tag]", cleaned)
    return cleaned


def _safe_attr(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.:-]", "_", str(value or "unknown"))


def _format_exc_chain(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(_format_exc_chain(sub) for sub in exc.exceptions)
    return f"{type(exc).__name__}: {exc}"


def wrap_untrusted_mcp_content(server: str, tool: str, text: str) -> str:
    """Neutralizes embedded boundary tags, redacts tokens, truncates, and wraps MCP output."""
    safe_server = _safe_attr(server)
    safe_tool = _safe_attr(tool)
    open_tag = f'<untrusted_mcp_content server="{safe_server}" tool="{safe_tool}">\n'
    close_tag = "\n</untrusted_mcp_content>"
    marker = "\n[...truncated]"

    scrubbed = _scrub_mcp_text(str(text or ""))
    max_total = int(getattr(config, "MCP_MAX_OUTPUT_CHARS", 6000))
    body_budget = max(0, max_total - len(open_tag) - len(close_tag))
    if len(scrubbed) > body_budget:
        trimmed_budget = max(0, body_budget - len(marker))
        scrubbed = scrubbed[:trimmed_budget].rstrip() + marker
    return f"{open_tag}{scrubbed}{close_tag}"


def _format_mcp_output(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (dict, list)):
        try:
            return json.dumps(raw, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(raw)
    return str(raw)


def split_mcp_tool_name(full_name: str, known_servers: Iterable[str]) -> tuple[str, str]:
    """Splits a namespaced `<server>_<tool>` name using longest matching server prefix."""
    for server in sorted(known_servers, key=len, reverse=True):
        prefix = f"{server}_"
        if full_name.startswith(prefix):
            return server, full_name[len(prefix) :]
    if "_" in full_name:
        server, tool = full_name.split("_", 1)
        return server, tool
    return "mcp", full_name


class MCPBridge:
    """Sync-safe bridge running async MCP tools on a dedicated daemon asyncio loop thread."""

    def __init__(
        self,
        connections: dict[str, dict[str, Any]],
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.connections = dict(connections)
        self._timeout = float(
            timeout_seconds
            if timeout_seconds is not None
            else getattr(config, "MCP_TOOL_TIMEOUT_SECONDS", 25.0)
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: Any | None = None
        self.discovered_tools: list[str] = []
        self.allowed_tools: list[StructuredTool] = []
        self.blocked_tools: list[str] = []

    def _create_mcp_client(self, connections: dict[str, dict[str, Any]]) -> Any:
        return MultiServerMCPClient(
            connections,  # type: ignore[arg-type]
            tool_name_prefix=True,
            handle_tool_errors=True,
        )

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None and not self._loop.is_closed():
            return self._loop
        ready = threading.Event()

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            ready.set()
            try:
                loop.run_forever()
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, name="sentineldesk-mcp-loop", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)
        if self._loop is None:
            raise RuntimeError("Failed to start MCP asyncio event loop thread.")
        return self._loop

    def _run_coro(self, coro: Any, *, timeout: float | None = None) -> Any:
        limit = self._timeout if timeout is None else timeout
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=limit)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"MCP operation timed out after {limit}s") from exc

    def _wrap_async_tool(self, async_tool: BaseTool) -> StructuredTool:
        full_name = str(async_tool.name)
        server, short_tool = split_mcp_tool_name(full_name, self.connections.keys())
        timeout_s = self._timeout

        def _sync_invoke(**kwargs: Any) -> str:
            loop = self._ensure_loop()
            future = asyncio.run_coroutine_threadsafe(async_tool.ainvoke(kwargs), loop)
            try:
                raw_result = future.result(timeout=timeout_s)
            except concurrent.futures.TimeoutError as exc:
                future.cancel()
                raise TimeoutError(f"MCP tool '{full_name}' timed out after {timeout_s}s") from exc
            return wrap_untrusted_mcp_content(server, short_tool, _format_mcp_output(raw_result))

        return StructuredTool(
            name=full_name,
            description=str(async_tool.description or f"MCP tool {full_name}"),
            args_schema=async_tool.args_schema,
            func=_sync_invoke,
        )

    def connect(self) -> list[StructuredTool]:
        """Connects to configured MCP servers, discovers tools, and filters by default-deny policy."""
        self.discovered_tools = []
        self.allowed_tools = []
        self.blocked_tools = []

        if not self.connections:
            return []

        self._ensure_loop()
        self._client = self._create_mcp_client(self.connections)
        raw_tools: list[BaseTool] = []
        failed_servers: list[tuple[str, str]] = []

        for server_name in self.connections:
            try:
                server_tools = self._run_coro(
                    self._client.get_tools(server_name=server_name),
                    timeout=max(self._timeout, 5.0),
                )
                raw_tools.extend(server_tools)
            except Exception as exc:  # noqa: BLE001 - isolate failing servers
                err_msg = _format_exc_chain(exc)
                failed_servers.append((server_name, err_msg))
                print(f"[warn] MCP server '{server_name}' failed to load: {err_msg}")

        if failed_servers and not raw_tools:
            first_name, first_err = failed_servers[0]
            raise RuntimeError(f"All MCP server(s) failed; '{first_name}': {first_err}")

        for tool_obj in raw_tools:
            name = str(tool_obj.name)
            self.discovered_tools.append(name)
            decision = evaluate_policy(name, {})
            if decision.level == PermissionLevel.BLOCKED or not decision.allowed:
                self.blocked_tools.append(name)
                continue
            self.allowed_tools.append(self._wrap_async_tool(tool_obj))

        return self.allowed_tools

    def close(self) -> None:
        """Idempotently shuts down the background MCP asyncio event loop thread."""
        loop = self._loop
        thread = self._thread
        self._loop = None
        self._thread = None
        self._client = None

        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


def _cli_check() -> int:
    path = config.MCP_CONFIG_PATH
    if not path.exists():
        print(f"No MCP config found at {path} (MCP_ENABLED={config.MCP_ENABLED}).")
        print("Copy mcp_servers.example.json to data/mcp_servers.json to configure servers.")
        return 0

    try:
        connections = load_mcp_connections(path, allow_missing_env=True)
    except (ValueError, TypeError, OSError) as exc:
        print(f"Error validating {path}: {exc}")
        return 1

    print(f"MCP config valid: {len(connections)} enabled server(s): {sorted(connections.keys())}")
    allowed = [
        (name, level.value)
        for name, level in sorted(MCP_TOOL_PERMISSIONS.items())
        if level != PermissionLevel.BLOCKED
    ]
    blocked = [
        name
        for name, level in sorted(MCP_TOOL_PERMISSIONS.items())
        if level == PermissionLevel.BLOCKED
    ]
    print(f"Policy manifest: {len(allowed)} allowed, {len(blocked)} explicitly blocked.")
    for name, level in allowed:
        print(f"  [ALLOW] {name} ({level})")
    for name in blocked:
        print(f"  [BLOCK] {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sentineldesk.mcp.bridge",
        description="Inspect and validate SentinelDesk MCP configuration and policy manifest.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate data/mcp_servers.json and display policy manifest without executing tools.",
    )
    args = parser.parse_args(argv)
    if args.check:
        return _cli_check()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
