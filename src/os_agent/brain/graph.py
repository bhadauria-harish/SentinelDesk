import re
import subprocess
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from os_agent import config
from os_agent.brain.prompts import AGENT_SYSTEM_PROMPT
from os_agent.brain.state import AgentState
from os_agent.history.db import REDACTED_KEYS, ActionHistoryDB, ExecutionStatus, redact_args
from os_agent.policy.permissions import evaluate_policy
from os_agent.tools.file_tools import FILE_TOOLS
from os_agent.tools.os_tools import OS_TOOLS
from os_agent.tools.winget_tools import WINGET_TOOLS
from os_agent.tools.gmail_tools import GMAIL_TOOLS


# --- Gmail Mock Tools (replaced when integrating gmail_credentials.json) ---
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
    *GMAIL_TOOLS,
]
TOOL_MAP = {t.name: t for t in TOOLS}
APPROVE_WORDS = {"yes", "y", "confirm", "do it", "go ahead", "approve"}
MAX_TOOL_ROUNDS_PER_TURN = 4


def _is_daily_quota_error(exc: Exception) -> bool:
    err_text = str(exc).lower()
    return any(
        marker in err_text
        for marker in ("requests per day", "(rpd)", "tokens per day", "(tpd)")
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    err_text = str(exc).lower()
    return (
        "429" in err_text
        or "rate limit" in err_text
        or "rate_limit" in err_text
        or "ratelimit" in err_text
        or "too many requests" in err_text
    )


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return True
    cls_name = type(exc).__name__.lower()
    err_text = str(exc).lower()
    return "timeout" in cls_name or "timed out" in err_text


def _retry_after_seconds(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    raw = None
    if headers and hasattr(headers, "get"):
        raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is not None:
        try:
            return min(max(float(raw), 0.0), config.ROUTER_RETRY_MAX_WAIT_S)
        except (TypeError, ValueError):
            pass
    # Exponential backoff: 1.0s, 2.0s, ... capped at ROUTER_RETRY_MAX_WAIT_S
    return min(1.0 * (2**attempt), config.ROUTER_RETRY_MAX_WAIT_S)


def _tool_rounds_in_current_turn(messages: list[Any]) -> int:
    rounds = 0
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            rounds += 1
    return rounds


def _format_confirmation_question(name: str, args: dict[str, Any]) -> str:
    """Builds a spoken confirmation prompt naming the target without leaking redacted fields."""
    if name == "send_email":
        recipient = str(args.get("recipient", "")).strip()
        subject = str(args.get("subject", "")).strip()
        if recipient and subject:
            return f"Confirm sending email to {recipient} about '{subject}'? Say confirm or cancel."
        if recipient:
            return f"Confirm sending email to {recipient}? Say confirm or cancel."

    if name == "install_app":
        app_name = str(args.get("app_name", "")).strip()
        if app_name:
            return f"Confirm installing {app_name}? Say confirm or cancel."

    if name == "move_file":
        source = str(args.get("source") or args.get("src") or "").strip()
        destination = str(args.get("destination") or args.get("dst") or "").strip()
        if source and destination:
            return f"Confirm moving {source} to {destination}? Say confirm or cancel."

    safe_parts = [
        f"{k}={v}"
        for k, v in args.items()
        if k.lower() not in REDACTED_KEYS and v is not None and str(v).strip()
    ]
    if safe_parts:
        target = ", ".join(safe_parts[:2])
        return f"Confirm {name.replace('_', ' ')} ({target})? Say confirm or cancel."

    return f"Confirm {name.replace('_', ' ')}? Say confirm or cancel."


def _format_cached_tool_result(status: ExecutionStatus, record: dict[str, Any]) -> str:
    """Rebuilds a ToolMessage for already-handled calls during LangGraph interrupt replays."""
    details = record.get("details") or ""
    if status == ExecutionStatus.COMPLETED:
        return details or "Action already completed."
    if status == ExecutionStatus.CANCELLED:
        return "Action cancelled by user."
    if status == ExecutionStatus.FAILED:
        if record.get("error_code") == "DENIED":
            return f"Blocked by policy: {details or 'Denied by policy.'}"
        return f"Tool failed: {details or 'Previous attempt failed.'}"
    if status == ExecutionStatus.UNKNOWN:
        return (
            f"Tool timed out with an unknown outcome: {details or 'No details recorded.'}. "
            "Please verify whether it completed before retrying."
        )
    return f"Action is already in status '{status.value}'."


def _invoke_llm_safely(llm, messages) -> AIMessage:
    for attempt in range(config.ROUTER_MAX_RETRIES + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            if _is_daily_quota_error(exc):
                print("[warn] Router daily quota (RPD/TPD) exhausted; skipping retries.")
                return AIMessage(
                    content="I hit the daily API limit for the AI model. Please try again later or switch models."
                )

            if _is_rate_limit_error(exc):
                if attempt < config.ROUTER_MAX_RETRIES:
                    wait_s = _retry_after_seconds(exc, attempt)
                    print(
                        f"[warn] Router rate-limited (429); retry {attempt + 1}/"
                        f"{config.ROUTER_MAX_RETRIES} in {wait_s:.1f}s"
                    )
                    time.sleep(wait_s)
                    continue
                print("[warn] Router rate-limit retries exhausted; returning spoken fallback.")
                return AIMessage(
                    content="I am hitting a rate limit right now. Please try again in a few seconds."
                )

            if _is_timeout_error(exc):
                print(f"[warn] Router request timed out: {exc}")
                return AIMessage(
                    content="That request timed out. Please try again in a moment."
                )

            raise


def _build_llm():
    return ChatGroq(
        api_key=config.get_secrets().groq_api_key,
        model=config.ROUTER_MODEL,
        temperature=0,
        timeout=config.ROUTER_TIMEOUT_S,
        max_retries=0,  # Keep retry/backoff centralized in _invoke_llm_safely
    ).bind_tools(TOOLS)


def build_graph(history_db: ActionHistoryDB | None = None):
    db = history_db or ActionHistoryDB()
    llm = _build_llm()

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *state["messages"]]
        response = _invoke_llm_safely(llm, messages)
        return {"messages": [response]}

    def tool_executor_node(state: AgentState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        tool_messages: list[ToolMessage] = []
        vision_stub_called = False

        for tool_call in last_message.tool_calls:
            name = tool_call["name"]
            args = tool_call["args"]
            call_id = tool_call["id"]

            if name == "vision_stub" and vision_stub_called:
                tool_messages.append(
                    ToolMessage(
                        content="Duplicate vision_stub call skipped.",
                        tool_call_id=call_id,
                    )
                )
                continue

            # 1. Policy check (default-deny + argument escalation)
            decision = evaluate_policy(name, args)

            # 2. Write-before-run in SQLite (idempotent on LangGraph resume)
            exec_id = db.create_execution(
                tool_name=name,
                args=args,
                permission_level=decision.level.value,
                execution_id=call_id,
            )
            existing = db.get_execution(exec_id)
            existing_status = (
                ExecutionStatus(existing["status"]) if existing else ExecutionStatus.PENDING
            )

            # 3. On replay, skip re-running non-interactive calls already past PENDING
            if not decision.requires_confirmation and existing_status != ExecutionStatus.PENDING:
                if name == "vision_stub":
                    vision_stub_called = True
                tool_messages.append(
                    ToolMessage(
                        content=_format_cached_tool_result(existing_status, existing or {}),
                        tool_call_id=call_id,
                    )
                )
                continue

            if not decision.allowed or name not in TOOL_MAP:
                if existing_status == ExecutionStatus.PENDING:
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

            if name == "vision_stub":
                vision_stub_called = True

            # 4. Confirmation gate (keep interrupt() order deterministic across LangGraph replays)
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
                if existing_status != ExecutionStatus.PENDING:
                    tool_messages.append(
                        ToolMessage(
                            content=_format_cached_tool_result(existing_status, existing or {}),
                            tool_call_id=call_id,
                        )
                    )
                    continue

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

            # 5. Execute & record final status (timeouts transition to UNKNOWN, no blind retry)
            db.transition(exec_id, ExecutionStatus.RUNNING, approval_result=approval_result)
            try:
                result = TOOL_MAP[name].invoke(args)
                db.transition(exec_id, ExecutionStatus.COMPLETED, details=str(result))
                tool_messages.append(ToolMessage(content=str(result), tool_call_id=call_id))
            except Exception as exc:
                if _is_timeout_error(exc):
                    db.transition(
                        exec_id,
                        ExecutionStatus.UNKNOWN,
                        error_code="TIMEOUT",
                        details=str(exc),
                    )
                    tool_messages.append(
                        ToolMessage(
                            content=(
                                f"Tool timed out with an unknown outcome: {exc}. "
                                "Please verify whether it completed before retrying."
                            ),
                            tool_call_id=call_id,
                        )
                    )
                else:
                    db.transition(
                        exec_id,
                        ExecutionStatus.FAILED,
                        error_code="TOOL_ERROR",
                        details=str(exc),
                    )
                    tool_messages.append(
                        ToolMessage(content=f"Tool failed: {exc}", tool_call_id=call_id)
                    )

        only_vision_stub = bool(last_message.tool_calls) and all(
            tc["name"] == "vision_stub" for tc in last_message.tool_calls
        )
        if only_vision_stub:
            return {
                "messages": [
                    *tool_messages,
                    AIMessage(
                        content="I can't do that yet, so I logged the request for later."
                    ),
                ]
            }

        if _tool_rounds_in_current_turn(state["messages"]) >= MAX_TOOL_ROUNDS_PER_TURN:
            return {
                "messages": [
                    *tool_messages,
                    AIMessage(
                        content="I stopped after a few tool attempts without finishing. Could you rephrase what you need?"
                    ),
                ]
            }

        return {"messages": tool_messages}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    def after_tools(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and not getattr(last_message, "tool_calls", None):
            return END
        return "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_executor_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_conditional_edges("tools", after_tools, {"agent": "agent", END: END})

    return builder.compile(checkpointer=MemorySaver())