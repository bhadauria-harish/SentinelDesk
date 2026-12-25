import json
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from os_agent import config
from os_agent.brain.graph import build_graph
from os_agent.history.db import ActionHistoryDB
from os_agent.voice.state_machine import VoiceStateMachine


def _append_latency_log(record: dict[str, Any]) -> None:
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with config.LATENCY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _extract_tool_names(messages: list[Any]) -> list[str]:
    names: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                names.append(str(tc["name"]))
    return names


def main() -> None:
    db = ActionHistoryDB()
    db.recover_after_crash()

    graph = build_graph(history_db=db)
    thread_config = {"configurable": {"thread_id": "voice-session-main"}}
    last_turn_meta: dict[str, Any] = {}

    def handle_voice_command(transcript: str) -> str:
        last_turn_meta.clear()
        last_turn_meta.update(
            {
                "transcript_chars": len(transcript),
                "was_confirmation_reply": False,
                "paused_for_approval": False,
                "tools": [],
                "error": None,
            }
        )

        try:
            state = graph.get_state(thread_config)
            prev_len = len(state.values.get("messages", [])) if state.values else 0

            if state.next:
                last_turn_meta["was_confirmation_reply"] = True
                result = graph.invoke(Command(resume=transcript), thread_config)
            else:
                result = graph.invoke(
                    {"messages": [HumanMessage(content=transcript)]},
                    thread_config,
                )

            new_messages = result.get("messages", [])[prev_len:]
            last_turn_meta["tools"] = _extract_tool_names(new_messages)

            updated_state = graph.get_state(thread_config)
            if updated_state.next and updated_state.tasks and updated_state.tasks[0].interrupts:
                last_turn_meta["paused_for_approval"] = True
                payload = updated_state.tasks[0].interrupts[0].value
                return str(payload.get("question", "Please confirm or cancel."))

            return str(result["messages"][-1].content)
        except Exception as exc:
            last_turn_meta["error"] = type(exc).__name__
            print(f"[error] Command failed ({type(exc).__name__}): {exc}")
            return "Sorry, something went wrong while handling that command."

    def record_turn_metrics(timing: dict[str, Any]) -> None:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "router_model": config.ROUTER_MODEL,
            **timing,
            **last_turn_meta,
        }
        _append_latency_log(entry)

    def clear_pending_interrupt() -> None:
        try:
            state = graph.get_state(thread_config)
            if state.next:
                graph.invoke(Command(resume="cancel"), thread_config)
        except Exception as exc:
            print(f"[warn] Failed to clear pending interrupt ({type(exc).__name__}): {exc}")

    vm = VoiceStateMachine(
        on_command=handle_voice_command,
        on_session_end=clear_pending_interrupt,
        on_turn_metrics=record_turn_metrics,
    )
    vm.run_forever()


if __name__ == "__main__":
    main()