import difflib
from pathlib import Path
from typing import Annotated, Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from sentineldesk import config

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "credentials",
    "browser_profile",
    "dist",
    "build",
}


class _CodingState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def _build_coding_llm(tools: list[Any]):
    return ChatGroq(
        api_key=config.get_secrets().groq_api_key,
        model=config.ROUTER_MODEL,
        temperature=0,
        timeout=config.ROUTER_TIMEOUT_S,
        max_retries=0,
    ).bind_tools(tools)


def run_langgraph_coding_fallback(
    *,
    task: str,
    project_dir: Path,
    mode: str,
    target_file: Path | None,
    validate_file_fn,
) -> str:
    """
    Scoped LangGraph fallback coding agent when no external agent CLI is installed.
    - mode='plan': strictly read-only inspection and concrete implementation plan.
    - mode='edit': allows exact unique search/replace edits on non-sensitive workspace files
      and returns a unified diff summary of all applied edits.
    """
    root = project_dir.resolve()
    applied_diffs: list[str] = []

    @tool
    def list_workspace_files(subdir: str = ".", max_files: int = 80) -> str:
        """List non-sensitive files inside the project directory."""
        base = (root / subdir).resolve()
        if not base.is_relative_to(root) or not base.is_dir():
            return f"Access denied or missing directory: '{subdir}'."
        found: list[str] = []
        limit = max(1, min(int(max_files), 120))
        for path in sorted(base.rglob("*")):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            if not path.is_file():
                continue
            ok, _reason = validate_file_fn(path, root)
            if not ok:
                continue
            found.append(str(path.relative_to(root)))
            if len(found) >= limit:
                break
        if not found:
            return "(no readable files found)"
        return "\n".join(found)

    @tool
    def read_workspace_file(rel_path: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read a bounded slice of a project file (numbered lines)."""
        candidate = (root / rel_path).resolve()
        ok, reason = validate_file_fn(candidate, root)
        if not ok:
            return f"Blocked: {reason}"
        if not candidate.is_file():
            return f"File not found: '{rel_path}'."
        try:
            lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            return f"Could not read file: {exc}"

        start = max(1, int(start_line))
        max_span = int(getattr(config, "CODING_MAX_READ_LINES", 200))
        end = min(len(lines), max(start, int(end_line)), start + max_span - 1)
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        body = "\n".join(numbered)
        max_chars = int(getattr(config, "CODING_MAX_READ_CHARS", 6000))
        if len(body) > max_chars:
            body = body[:max_chars].rstrip() + "\n[...truncated]"
        return f"File: {candidate.relative_to(root)} (lines {start}-{end} of {len(lines)})\n{body}"

    @tool
    def replace_in_file(rel_path: str, old_text: str, new_text: str) -> str:
        """Apply an exact, unique text replacement inside one workspace file."""
        if mode != "edit":
            return "Blocked: edits are disabled in 'plan' mode."
        candidate = (root / rel_path).resolve()
        ok, reason = validate_file_fn(candidate, root)
        if not ok:
            return f"Blocked: {reason}"
        if not candidate.is_file():
            return f"File not found: '{rel_path}'."
        if not old_text:
            return "Rejected: old_text cannot be empty."

        original = candidate.read_text(encoding="utf-8")
        occurrences = original.count(old_text)
        if occurrences == 0:
            return "Rejected: old_text was not found verbatim in the file."
        if occurrences > 1:
            return (
                f"Rejected: old_text matched {occurrences} times. "
                "Include more surrounding lines so the match is unique."
            )

        updated = original.replace(old_text, new_text, 1)
        candidate.write_text(updated, encoding="utf-8")

        rel_str = str(candidate.relative_to(root))
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel_str}",
                tofile=f"b/{rel_str}",
                n=2,
            )
        )
        applied_diffs.append(diff.strip())
        return f"Updated {rel_str} successfully.\n{diff[:1000]}"

    sub_tools = [list_workspace_files, read_workspace_file]
    if mode == "edit":
        sub_tools.append(replace_in_file)

    tool_map = {t.name: t for t in sub_tools}
    llm = _build_coding_llm(sub_tools)
    max_rounds = int(getattr(config, "CODING_FALLBACK_MAX_ROUNDS", 5))

    system_prompt = (
        "You are a scoped local coding sub-agent running inside a single approved project workspace.\n"
        f"Workspace root: {root}\n"
        f"Mode: {mode.upper()}\n"
        "Rules:\n"
        "1. Inspect only the files needed to complete the task.\n"
        "2. In PLAN mode, do NOT modify files; give a concise diagnosis and concrete step-by-step plan.\n"
        "3. In EDIT mode, read the target file first, then apply minimal, exact replacements using replace_in_file.\n"
        "4. Never try to access files outside the workspace or read secrets (.env, tokens, keys).\n"
        "5. Keep the final answer concise and technical."
    )

    def _rounds_used(messages: list[Any]) -> int:
        return sum(1 for m in messages if isinstance(m, AIMessage) and getattr(m, "tool_calls", None))

    def coder_node(state: _CodingState) -> dict[str, Any]:
        resp = llm.invoke([SystemMessage(content=system_prompt), *state["messages"]])
        return {"messages": [resp]}

    def sub_tool_node(state: _CodingState) -> dict[str, Any]:
        last = state["messages"][-1]
        tool_calls = list(getattr(last, "tool_calls", None) or [])
        out_msgs: list[Any] = []
        for tc in tool_calls:
            fn = tool_map.get(tc["name"])
            if fn is None:
                out_msgs.append(ToolMessage(content=f"Unknown or disabled tool: {tc['name']}", tool_call_id=tc["id"]))
                continue
            try:
                res = fn.invoke(tc.get("args") or {})
                out_msgs.append(ToolMessage(content=str(res), tool_call_id=tc["id"]))
            except Exception as exc:  # noqa: BLE001 - sub-agent tool boundary
                out_msgs.append(ToolMessage(content=f"Tool error: {exc}", tool_call_id=tc["id"]))

        if _rounds_used(state["messages"]) >= max_rounds:
            out_msgs.append(
                AIMessage(content="Stopped after reaching the fallback coding agent step limit.")
            )
        return {"messages": out_msgs}

    def _route_after_coder(state: _CodingState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    def _route_after_tools(state: _CodingState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None):
            return END
        return "coder"

    builder = StateGraph(_CodingState)
    builder.add_node("coder", coder_node)
    builder.add_node("tools", sub_tool_node)
    builder.add_edge(START, "coder")
    builder.add_conditional_edges("coder", _route_after_coder, {"tools": "tools", END: END})
    builder.add_conditional_edges("tools", _route_after_tools, {"coder": "coder", END: END})
    app = builder.compile()

    target_hint = ""
    if target_file is not None:
        try:
            target_hint = f"\nPrimary target file: {target_file.resolve().relative_to(root)}"
        except ValueError:
            pass

    final_state = app.invoke(
        {"messages": [HumanMessage(content=f"Task ({mode} mode): {task}{target_hint}")]}
    )
    answer = str(final_state["messages"][-1].content or "").strip()

    if applied_diffs:
        diff_summary = "\n\n".join(applied_diffs)
        return f"{answer}\n\nApplied diffs:\n{diff_summary}"
    return answer or "Fallback coding agent finished with no text output."