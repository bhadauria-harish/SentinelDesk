import json
from datetime import UTC, datetime
from typing import Any

import sounddevice as sd
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from sentineldesk import config
from sentineldesk.brain.graph import build_graph, create_sqlite_checkpointer
from sentineldesk.brain.providers import (
    normalize_message_text,
    resolve_llm_model,
    resolve_llm_provider,
)
from sentineldesk.history.db import ActionHistoryDB
from sentineldesk.safety.emergency_stop import (
    GlobalStopHotkey,
    clear_stop,
    is_stop_requested,
    register_stop_callback,
    unregister_stop_callback,
)
from sentineldesk.tools.browser_tools import close_browser_session
from sentineldesk.voice.state_machine import VoiceStateMachine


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

    llm_provider = resolve_llm_provider()
    llm_model = resolve_llm_model(llm_provider, role="router")
    checkpointer, checkpoint_conn = create_sqlite_checkpointer(config.CHECKPOINTS_DB)
    graph = build_graph(history_db=db, checkpointer=checkpointer)
    thread_config = {"configurable": {"thread_id": "voice-session-main"}}
    last_turn_meta: dict[str, Any] = {}

    def handle_voice_command(transcript: str) -> str:
        last_turn_meta.clear()
        last_turn_meta.update(
            {
                "transcript_chars": len(transcript),
                "was_confirmation_reply": False,
                "paused_for_approval": False,
                "emergency_stopped": False,
                "tools": [],
                "error": None,
            }
        )

        try:
            state = graph.get_state(thread_config)
            prev_len = len(state.values.get("messages", [])) if state.values else 0

            if state.next:
                last_turn_meta["was_confirmation_reply"] = True
                # If Ctrl+Alt+X was hit while waiting for approval, force-cancel cleanly in SQLite
                if is_stop_requested():
                    last_turn_meta["emergency_stopped"] = True
                    clear_stop()
                    graph.invoke(Command(resume="cancel"), thread_config)
                    return "Emergency stop triggered. Pending action cancelled."
                result = graph.invoke(Command(resume=transcript), thread_config)
            else:
                clear_stop()
                result = graph.invoke(
                    {"messages": [HumanMessage(content=transcript)]},
                    thread_config,
                )

            if is_stop_requested():
                last_turn_meta["emergency_stopped"] = True

            new_messages = result.get("messages", [])[prev_len:]
            last_turn_meta["tools"] = _extract_tool_names(new_messages)

            updated_state = graph.get_state(thread_config)
            if updated_state.next and updated_state.tasks and updated_state.tasks[0].interrupts:
                last_turn_meta["paused_for_approval"] = True
                payload = updated_state.tasks[0].interrupts[0].value
                return str(payload.get("question", "Please confirm or cancel."))

            return normalize_message_text(result["messages"][-1].content)
        except Exception as exc:  # noqa: BLE001 - voice turn boundary
            last_turn_meta["error"] = type(exc).__name__
            print(f"[error] Command failed ({type(exc).__name__}): {exc}")
            return "Sorry, something went wrong while handling that command."

    def record_turn_metrics(timing: dict[str, Any]) -> None:
        entry = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "llm_provider": llm_provider,
            "router_model": llm_model,
            **timing,
            **last_turn_meta,
        }
        _append_latency_log(entry)

    def clear_pending_interrupt() -> None:
        try:
            state = graph.get_state(thread_config)
            if state.next:
                clear_stop()
                graph.invoke(Command(resume="cancel"), thread_config)
        except Exception as exc:  # noqa: BLE001 - cleanup must not crash shutdown
            print(f"[warn] Failed to clear pending interrupt ({type(exc).__name__}): {exc}")

    stop_hotkey = GlobalStopHotkey()
    register_stop_callback(sd.stop)
    stop_hotkey.start()

    vm = VoiceStateMachine(
        on_command=handle_voice_command,
        on_session_end=clear_pending_interrupt,
        on_turn_metrics=record_turn_metrics,
    )

    print(
        f"[{config.APP_NAME}] Starting voice agent "
        f"(llm: {llm_provider}/{llm_model}, wake word: '{config.WAKE_WORD}')..."
    )
    try:
        vm.run_forever()
    except KeyboardInterrupt:
        print("\n[info] Shutting down voice agent...")
    finally:
        clear_pending_interrupt()
        stop_hotkey.stop()
        unregister_stop_callback(sd.stop)
        close_browser_session()
        checkpoint_conn.close()


if __name__ == "__main__":
    main()