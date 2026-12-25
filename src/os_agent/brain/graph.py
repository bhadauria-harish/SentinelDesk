import json
import re
from typing import Any

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from os_agent import config
from os_agent.brain.prompts import AGENT_SYSTEM_PROMPT
from os_agent.brain.state import AgentState
from os_agent.history.db import ActionHistoryDB, ExecutionStatus, redact_args
from os_agent.policy.permissions import evaluate_policy
from os_agent.tools.file_tools import FILE_TOOLS
from os_agent.tools.os_tools import OS_TOOLS
from os_agent.tools.winget_tools import WINGET_TOOLS


# --- Phase 3 Mock Tools (replaced with real Hands in Phases 4 & 5) ---
@tool
def check_unread_emails() -> str:
    """Check unread emails and return recent senders and subjects."""
    return "You have 2 unread emails: one from Rahul Sharma about 'Project Deadline', and one from GitHub about a pull request."


@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """Send an email to a recipient."""
    return f"Email sent to {recipient} with subject '{subject}'."


TOOLS = [
    *OS_TOOLS,
    *FILE_TOOLS,
    *WINGET_TOOLS,
    check_unread_emails,
    send_email,
]
TOOL_MAP = {t.name: t for t in TOOLS}
APPROVE_WORDS = {"yes", "y", "confirm", "do it", "go ahead", "approve"}


def _format_confirmation_question(tool_name: str, args: dict[str, Any]) -> str:
    """Builds a concise spoken confirmation prompt naming the exact target without leaking secrets."""
    safe_args = redact_args(args)
    if tool_name == "send_email":
        recipient = safe_args.get("recipient", "unknown recipient")
        subject = safe_args.get("subject", "no subject")
        return f"Confirm sending email to {recipient} with subject {subject}? Say confirm or cancel."
    if tool_name == "install_app":
        app_name = safe_args.get("app_name", "unknown app")
        return f"Confirm installing {app_name} using winget? Say confirm or cancel."
    if safe_args:
        summary = ", ".join(
            f"{key.replace('_', ' ')} {value}"
            for key, value in safe_args.items()
            if value != "[REDACTED]"
        )
        if summary:
            return f"Confirm {tool_name.replace('_', ' ')} with {summary}? Say confirm or cancel."
    return f"Confirm {tool_name.replace('_', ' ')}? Say confirm or cancel."


def _replayed_tool_message(record: dict[str, Any], call_id: str) -> ToolMessage | None:
    """Returns a cached ToolMessage when LangGraph replays an already-processed call on resume."""
    status = ExecutionStatus(record["status"])
    details = record.get("details") or ""
    if status == ExecutionStatus.COMPLETED:
        return ToolMessage(content=details, tool_call_id=call_id)
    if status == ExecutionStatus.FAILED:
        if record.get("error_code") == "DENIED":
            return ToolMessage(content=f"Blocked by policy: {details}", tool_call_id=call_id)
        return ToolMessage(content=f"Tool failed: {details}", tool_call_id=call_id)
    if status == ExecutionStatus.CANCELLED:
        return ToolMessage(content="Action cancelled by user.", tool_call_id=call_id)
    if status == ExecutionStatus.UNKNOWN:
        return ToolMessage(
            content="Previous execution status is unknown. Please verify before retrying.",
            tool_call_id=call_id,
        )
    if status == ExecutionStatus.RUNNING:
        return ToolMessage(
            content="Action is already running or did not finish cleanly; not retrying.",
            tool_call_id=call_id,
        )
    return None


def _build_llm():
    return ChatGroq(
        api_key=config.get_secrets().groq_api_key,
        model=config.ROUTER_MODEL,
        temperature=0,
    ).bind_tools(TOOLS)


def build_graph(history_db: ActionHistoryDB | None = None):
    db = history_db or ActionHistoryDB()
    llm = _build_llm()

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *state["messages"]]
        response = llm.invoke(messages)
        return {"messages": [response]}

    def tool_executor_node(state: AgentState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        tool_messages: list[ToolMessage] = []

        for tool_call in last_message.tool_calls:
            name = tool_call["name"]
            args = tool_call["args"]
            call_id = tool_call["id"]

            # 1. Policy check (default-deny + argument escalation)
            decision = evaluate_policy(name, args)

            # 2. Write-before-run in SQLite (safe on LangGraph resume & guards call_id reuse)
            sanitized_json = json.dumps(redact_args(args))
            existing = db.get_execution(call_id)
            if existing is not None:
                same_request = (
                    existing["tool_name"] == name
                    and existing["redacted_args"] == sanitized_json
                )
                if same_request:
                    replayed = _replayed_tool_message(existing, call_id)
                    if replayed is not None:
                        tool_messages.append(replayed)
                        continue
                    exec_id = call_id
                else:
                    # Avoid colliding with an older execution when a call_id is reused.
                    exec_id = db.create_execution(
                        tool_name=name,
                        args=args,
                        permission_level=decision.level.value,
                    )
            else:
                exec_id = db.create_execution(
                    tool_name=name,
                    args=args,
                    permission_level=decision.level.value,
                    execution_id=call_id,
                )

            if not decision.allowed or name not in TOOL_MAP:
                db.transition(
                    exec_id,
                    ExecutionStatus.FAILED,
                    approval_result="blocked",
                    error_code="DENIED",
                    details=decision.reason,
                )
                tool_messages.append(
                    ToolMessage(content=f"Blocked by policy: {decision.reason}", tool_call_id=call_id)
                )
                continue

            # 3. Confirmation gate if required
            approval_result = "auto"
            if decision.requires_confirmation:
                user_reply = interrupt(
                    {
                        "execution_id": exec_id,
                        "tool": name,
                        "args": redact_args(args),
                        "question": _format_confirmation_question(name, args),
                    }
                )
                normalized_reply = re.sub(r"[^\w\s]", "", str(user_reply)).strip().lower()
                if normalized_reply not in APPROVE_WORDS:
                    db.transition(
                        exec_id,
                        ExecutionStatus.CANCELLED,
                        approval_result="rejected",
                        details=f"User replied: {user_reply}",
                    )
                    tool_messages.append(
                        ToolMessage(content="Action cancelled by user.", tool_call_id=call_id)
                    )
                    continue
                approval_result = "approved"

            # 4. Execute & record final status
            db.transition(exec_id, ExecutionStatus.RUNNING, approval_result=approval_result)
            try:
                result = TOOL_MAP[name].invoke(args)
                db.transition(exec_id, ExecutionStatus.COMPLETED, details=str(result))
                tool_messages.append(ToolMessage(content=str(result), tool_call_id=call_id))
            except TimeoutError as exc:
                db.transition(
                    exec_id,
                    ExecutionStatus.UNKNOWN,
                    error_code="TIMEOUT",
                    details=str(exc),
                )
                tool_messages.append(
                    ToolMessage(
                        content=f"Action timed out with unknown result: {exc}. Do not retry automatically.",
                        tool_call_id=call_id,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - tool execution boundary
                db.transition(
                    exec_id,
                    ExecutionStatus.FAILED,
                    error_code="TOOL_ERROR",
                    details=str(exc),
                )
                tool_messages.append(
                    ToolMessage(content=f"Tool failed: {exc}", tool_call_id=call_id)
                )

        return {"messages": tool_messages}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_executor_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=MemorySaver())