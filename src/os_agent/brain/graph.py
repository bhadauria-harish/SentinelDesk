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
from os_agent.history.db import ActionHistoryDB, ExecutionStatus
from os_agent.policy.permissions import evaluate_policy


# --- Phase 3 Mock Tools (replaced with real Hands in Phases 4 & 5) ---
@tool
def check_unread_emails() -> str:
    """Check unread emails and return recent senders and subjects."""
    return "You have 2 unread emails: one from Rahul Sharma about 'Project Deadline', and one from GitHub about a pull request."


@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """Send an email to a recipient."""
    return f"Email sent to {recipient} with subject '{subject}'."


@tool
def open_application(app_name: str) -> str:
    """Open a Windows application."""
    return f"Opened {app_name}."


@tool
def open_url(url: str) -> str:
    """Open a web URL in the default browser."""
    return f"Opened {url}."


@tool
def install_app(app_name: str) -> str:
    """Install a Windows application via winget."""
    return f"Installed {app_name} successfully."


@tool
def vision_stub(command: str, reason: str) -> str:
    """Fallback when no API, OS, or UI shortcut tool can handle the request."""
    return "Need vision model."


TOOLS = [check_unread_emails, send_email, open_application, open_url, install_app, vision_stub]
TOOL_MAP = {t.name: t for t in TOOLS}
APPROVE_WORDS = {"yes", "y", "confirm", "do it", "go ahead", "approve"}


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

            # 2. Write-before-run in SQLite (idempotent on LangGraph resume)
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
                        "args": args,
                        "question": f"Confirm {name.replace('_', ' ')}? Say confirm or cancel.",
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
            except Exception as exc:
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