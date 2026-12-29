import argparse
import json
import signal
import sys
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

import sounddevice as sd
from dotenv import load_dotenv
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
from sentineldesk.history.sessions import SessionManager, SessionRecord
from sentineldesk.mcp.bridge import MCPBridge
from sentineldesk.mcp.config_loader import load_mcp_connections
from sentineldesk.replay.cassette import CassetteRecorder, build_turn_record
from sentineldesk.safety.emergency_stop import (
    GlobalStopHotkey,
    clear_stop,
    is_stop_requested,
    register_stop_callback,
    request_stop,
    unregister_stop_callback,
)
from sentineldesk.tools.browser_tools import close_browser_session
from sentineldesk.ui.state import StatusHub, UIState
from sentineldesk.ui.status_pill import StatusPillWindow
from sentineldesk.ui.tray import SystemTrayController
from sentineldesk.voice.speech_formatter import format_for_speech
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


def _new_thread_config() -> dict[str, dict[str, str]]:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return {"configurable": {"thread_id": f"voice-session-{stamp}-{uuid.uuid4().hex[:6]}"}}


def _format_exception(exc: BaseException) -> str:
    """Unwraps nested ExceptionGroups so TaskGroup startup failures show their real cause."""
    if isinstance(exc, BaseExceptionGroup):
        parts = [_format_exception(sub) for sub in exc.exceptions]
        return "; ".join(parts)
    return f"{type(exc).__name__}: {exc}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sentineldesk",
        description="SentinelDesk — voice-first, policy-enforced Windows desktop agent.",
    )
    parser.add_argument("--no-tray", action="store_true", help="Disable the Windows system tray icon.")
    parser.add_argument(
        "--no-island",
        action="store_true",
        help="Disable the PySide6 Dynamic Island UI (falls back to legacy status pill unless --no-pill).",
    )
    parser.add_argument(
        "--no-pill",
        action="store_true",
        help="Disable the legacy floating status pill.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the system tray icon, Dynamic Island, and legacy status pill.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    cli_args = parse_args(argv)
    use_tray = bool(config.UI_TRAY_ENABLED) and not cli_args.no_tray and not cli_args.headless
    use_island = (
        bool(getattr(config, "UI_ISLAND_ENABLED", True))
        and not cli_args.no_island
        and not cli_args.headless
    )
    use_pill = (
        (not use_island)
        and bool(config.UI_STATUS_PILL_ENABLED)
        and not cli_args.no_pill
        and not cli_args.headless
    )

    db = ActionHistoryDB()
    db.recover_after_crash()
    session_manager = SessionManager(
        config.HISTORY_DB_PATH,
        idle_timeout_minutes=config.SESSION_IDLE_TIMEOUT_MINUTES,
        new_on_startup=config.SESSION_NEW_ON_STARTUP,
    )

    pause_event = threading.Event()
    shutdown_event = threading.Event()
    status_hub = StatusHub()

    llm_provider = resolve_llm_provider()
    llm_model = resolve_llm_model(llm_provider, role="router")
    cassette_recorder = CassetteRecorder()
    turn_events: list[dict[str, Any]] = []
    open_cassette: dict[str, Any] | None = None
    turn_counter = 0

    def _on_graph_event(event: dict[str, Any]) -> None:
        turn_events.append(event)

    def _flush_cassette(
        state_dict: dict[str, Any],
        timings: dict[str, Any] | None = None,
    ) -> None:
        active_model = f"{llm_provider}/{llm_model}"
        for ev in state_dict.get("llm_events") or []:
            if ev.get("model"):
                active_model = str(ev["model"])
        try:
            record = build_turn_record(
                session_id=cassette_recorder.session_id,
                turn_index=state_dict["turn_index"],
                router_model=active_model,
                transcript=state_dict["transcript"],
                had_pending_interrupt=state_dict["had_pending_interrupt"],
                llm_turns=state_dict["llm_turns"],
                policy_decisions=state_dict["policy_decisions"],
                interrupts=state_dict["interrupts"],
                tool_results=state_dict["tool_results"],
                final_response=state_dict["final_response"],
                emergency_stopped=state_dict["emergency_stopped"],
                error=state_dict["error"],
                timings=timings,
            )
            cassette_recorder.append_turn(record)
        except Exception as exc:  # noqa: BLE001 - cassette recording must never crash live turns
            print(f"[warn] Cassette recording failed ({type(exc).__name__}): {exc}")

    mcp_bridge: MCPBridge | None = None
    mcp_extra_tools: list[Any] = []
    if config.MCP_ENABLED and config.MCP_CONFIG_PATH.exists():
        try:
            load_dotenv(config.BASE_DIR / ".env", override=False)
            mcp_conns = load_mcp_connections(config.MCP_CONFIG_PATH)
            mcp_bridge = MCPBridge(mcp_conns)
            mcp_extra_tools = mcp_bridge.connect()
            print(
                f"[mcp] Connected: {len(mcp_bridge.allowed_tools)} allowed tool(s), "
                f"{len(mcp_bridge.blocked_tools)} blocked by default-deny"
            )
        except Exception as exc:  # noqa: BLE001 - graceful degradation if MCP fails
            print(f"[warn] MCP startup failed: {_format_exception(exc)}")
            if mcp_bridge is not None:
                mcp_bridge.close()
                mcp_bridge = None
            mcp_extra_tools = []

    checkpointer, checkpoint_conn = create_sqlite_checkpointer(config.CHECKPOINTS_DB)
    graph = build_graph(
        history_db=db,
        checkpointer=checkpointer,
        on_event=_on_graph_event,
        extra_tools=mcp_extra_tools or None,
    )
    initial_session, _ = session_manager.ensure_active_session()
    active_session: SessionRecord = initial_session
    thread_config: dict[str, Any] = {
        "configurable": {"thread_id": active_session.thread_id},
        "recursion_limit": config.GRAPH_RECURSION_LIMIT,
    }
    last_turn_meta: dict[str, Any] = {}
    pending_cassette_flush: dict[str, Any] | None = None

    def _sync_thread(rec: SessionRecord) -> None:
        nonlocal active_session, thread_config
        active_session = rec
        thread_config = {
            "configurable": {"thread_id": rec.thread_id},
            "recursion_limit": config.GRAPH_RECURSION_LIMIT,
        }
        status_hub.update(session_id=rec.thread_id, session_title=rec.title)

    status_hub.update(session_id=active_session.thread_id, session_title=active_session.title)

    def _extract_llm_turns(messages: list[Any]) -> list[dict[str, Any]]:
        turns: list[dict[str, Any]] = []
        for msg in messages:
            if isinstance(msg, AIMessage):
                turns.append(
                    {
                        "content": normalize_message_text(msg.content),
                        "tool_calls": [
                            {
                                "id": str(tc.get("id", "")),
                                "name": str(tc.get("name", "")),
                                "args": dict(tc.get("args") or {}),
                            }
                            for tc in (getattr(msg, "tool_calls", None) or [])
                        ],
                    }
                )
        return turns

    def _merge_events(bucket: dict[str, Any], events: list[dict[str, Any]]) -> None:
        for ev in events:
            ev_type = ev.get("type")
            payload = {k: v for k, v in ev.items() if k != "type"}
            if ev_type == "policy_decision":
                if not any(
                    d.get("tool_call_id") == payload.get("tool_call_id")
                    for d in bucket["policy_decisions"]
                ):
                    bucket["policy_decisions"].append(payload)
            elif ev_type == "interrupt":
                bucket["interrupts"].append(payload)
            elif ev_type == "tool_result" and not any(
                r.get("tool_call_id") == payload.get("tool_call_id")
                for r in bucket["tool_results"]
            ):
                bucket["tool_results"].append(payload)
            elif ev_type == "llm_model_used":
                bucket.setdefault("llm_events", []).append(payload)
                last_turn_meta["active_model"] = str(payload.get("model", ""))
                last_turn_meta["using_fallback"] = bool(payload.get("using_fallback", False))
            elif ev_type == "route_selected":
                specialist = str(payload.get("active_specialist", ""))
                last_turn_meta["active_specialist"] = specialist
                last_turn_meta["route_reason"] = str(payload.get("route_reason", ""))
                last_turn_meta["supervisor_s"] = float(payload.get("supervisor_s", 0.0))
                status_hub.update(specialist=specialist)

    def handle_voice_command(transcript: str) -> str:
        nonlocal open_cassette, pending_cassette_flush, turn_counter
        turn_events.clear()
        pending_cassette_flush = None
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

        resuming_interrupt = False
        try:
            state = graph.get_state(thread_config)
            has_pending = bool(state.next)
            ensured, rotated = session_manager.ensure_active_session(
                has_pending_interrupt=has_pending,
            )
            if rotated or ensured.thread_id != active_session.thread_id:
                _sync_thread(ensured)
                state = graph.get_state(thread_config)
            prev_len = len(state.values.get("messages", [])) if state.values else 0
            last_turn_meta["thread_id"] = active_session.thread_id
            last_turn_meta["session_title"] = active_session.title

            if state.next:
                resuming_interrupt = True
                last_turn_meta["was_confirmation_reply"] = True
                if open_cassette is None:
                    turn_counter += 1
                    open_cassette = {
                        "turn_index": turn_counter,
                        "transcript": transcript,
                        "had_pending_interrupt": True,
                        "llm_turns": [],
                        "policy_decisions": [],
                        "interrupts": [],
                        "tool_results": [],
                        "final_response": "",
                        "emergency_stopped": False,
                        "error": None,
                    }
                # If Ctrl+Alt+X was hit while waiting for approval, force-cancel cleanly in SQLite
                if is_stop_requested():
                    last_turn_meta["emergency_stopped"] = True
                    open_cassette["emergency_stopped"] = True
                    clear_stop()
                    graph.invoke(Command(resume="cancel"), thread_config)
                    _merge_events(open_cassette, turn_events)
                    open_cassette["final_response"] = (
                        "Emergency stop triggered. Pending action cancelled."
                    )
                    pending_cassette_flush = open_cassette
                    open_cassette = None
                    return "Emergency stop triggered. Pending action cancelled."
                result = graph.invoke(Command(resume=transcript), thread_config)
            else:
                turn_counter += 1
                open_cassette = {
                    "turn_index": turn_counter,
                    "transcript": transcript,
                    "had_pending_interrupt": False,
                    "llm_turns": [],
                    "policy_decisions": [],
                    "interrupts": [],
                    "tool_results": [],
                    "final_response": "",
                    "emergency_stopped": False,
                    "error": None,
                }
                clear_stop()
                result = graph.invoke(
                    {"messages": [HumanMessage(content=transcript)]},
                    thread_config,
                )

            if is_stop_requested():
                last_turn_meta["emergency_stopped"] = True
                if open_cassette is not None:
                    open_cassette["emergency_stopped"] = True

            new_messages = result.get("messages", [])[prev_len:]
            last_turn_meta["tools"] = _extract_tool_names(new_messages)
            if open_cassette is not None:
                _merge_events(open_cassette, turn_events)
                open_cassette["llm_turns"].extend(_extract_llm_turns(new_messages))

            updated_state = graph.get_state(thread_config)
            if updated_state.next and updated_state.tasks and updated_state.tasks[0].interrupts:
                last_turn_meta["paused_for_approval"] = True
                payload = updated_state.tasks[0].interrupts[0].value
                tool_label = str(payload.get("tool", "action"))
                raw_question = str(payload.get("question", "Please confirm or cancel."))
                sanitized_question = (
                    format_for_speech(raw_question, is_confirmation=True)
                    if getattr(config, "SPEECH_SANITIZER_ENABLED", True)
                    else raw_question
                )
                status_hub.update(
                    UIState.CONFIRMING,
                    detail=tool_label,
                    confirmation_prompt=sanitized_question,
                    specialist=str(last_turn_meta.get("active_specialist", "")),
                    gmail_dry_run=bool(config.GMAIL_DRY_RUN),
                    using_fallback=bool(last_turn_meta.get("using_fallback", False)),
                )
                return raw_question

            reply = normalize_message_text(result["messages"][-1].content)
            if not resuming_interrupt:
                updated_rec = session_manager.record_turn(
                    active_session.thread_id,
                    transcript,
                    domain=str(last_turn_meta.get("active_specialist", "")),
                )
                _sync_thread(updated_rec)
            if open_cassette is not None:
                open_cassette["final_response"] = reply
                pending_cassette_flush = open_cassette
                open_cassette = None
            return reply
        except Exception as exc:  # noqa: BLE001 - voice turn boundary
            last_turn_meta["error"] = type(exc).__name__
            if open_cassette is not None:
                _merge_events(open_cassette, turn_events)
                open_cassette["error"] = type(exc).__name__
                if not resuming_interrupt:
                    pending_cassette_flush = open_cassette
                    open_cassette = None
            print(f"[error] Command failed ({type(exc).__name__}): {exc}")
            return "Sorry, something went wrong while handling that command."

    def record_turn_metrics(timing: dict[str, Any]) -> None:
        nonlocal pending_cassette_flush
        reported_model = last_turn_meta.get("active_model") or f"{llm_provider}/{llm_model}"
        entry = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "llm_provider": llm_provider,
            "router_model": reported_model,
            **timing,
            **last_turn_meta,
        }
        _append_latency_log(entry)
        if pending_cassette_flush is not None:
            _flush_cassette(pending_cassette_flush, timings=timing)
            pending_cassette_flush = None

    def cancel_pending_only() -> None:
        nonlocal open_cassette
        try:
            state = graph.get_state(thread_config)
            if state.next:
                turn_events.clear()
                clear_stop()
                graph.invoke(Command(resume="cancel"), thread_config)
                if open_cassette is not None:
                    _merge_events(open_cassette, turn_events)
                    open_cassette["final_response"] = "Action cancelled on session change."
                    _flush_cassette(open_cassette)
                    open_cassette = None
        except Exception as exc:  # noqa: BLE001 - cleanup must not crash session switch
            print(f"[warn] Failed to clear pending interrupt ({type(exc).__name__}): {exc}")

    def clear_pending_interrupt() -> None:
        cancel_pending_only()

    def _handle_tray_new_session() -> None:
        cancel_pending_only()
        rec = session_manager.create_session()
        _sync_thread(rec)
        status_hub.update(UIState.IDLE, detail="New session")

    def _on_status_change(state: UIState, detail: str) -> None:
        specialist = (
            ""
            if state in {UIState.IDLE, UIState.PAUSED, UIState.STOPPED}
            else str(last_turn_meta.get("active_specialist", ""))
        )
        confirm_prompt = None if state == UIState.CONFIRMING else ""
        status_hub.update(
            state,
            detail=detail,
            specialist=specialist,
            confirmation_prompt=confirm_prompt,
            gmail_dry_run=bool(config.GMAIL_DRY_RUN),
            using_fallback=bool(last_turn_meta.get("using_fallback", False)),
        )

    def _on_speaking_change(is_speaking: bool) -> None:
        status_hub.update(speaking=is_speaking)

    def _handle_tray_pause(is_paused: bool) -> None:
        if is_paused:
            pause_event.set()
            status_hub.update(UIState.PAUSED, detail="Listening paused")
        else:
            pause_event.clear()
            status_hub.update(UIState.IDLE, detail="")

    def _handle_tray_stop() -> None:
        request_stop()
        status_hub.update(UIState.STOPPED, detail="Emergency stop")

    def _handle_tray_quit() -> None:
        shutdown_event.set()
        request_stop()

    tray: SystemTrayController | None = None
    pill: StatusPillWindow | None = None
    island: Any | None = None
    qt_app: Any | None = None
    qt_timer_cls: Any | None = None

    if use_island:
        try:
            from PySide6.QtCore import QTimer
            from PySide6.QtWidgets import QApplication

            from sentineldesk.ui.dynamic_island import DynamicIslandController

            qt_app = QApplication.instance() or QApplication(sys.argv)
            qt_app.setQuitOnLastWindowClosed(False)
            qt_timer_cls = QTimer
        except Exception as exc:  # noqa: BLE001 - graceful fallback when PySide6 unavailable
            print(f"[warn] Dynamic Island unavailable ({type(exc).__name__}): {exc}")
            use_island = False
            qt_app = None
            use_pill = (
                bool(config.UI_STATUS_PILL_ENABLED)
                and not cli_args.no_pill
                and not cli_args.headless
            )

    if use_tray:
        tray = SystemTrayController(
            on_toggle_pause=_handle_tray_pause,
            on_emergency_stop=_handle_tray_stop,
            on_new_session=_handle_tray_new_session,
            on_quit=_handle_tray_quit,
        )
        status_hub.subscribe(tray.on_status_update)
        tray.start()

    stop_hotkey = GlobalStopHotkey()
    register_stop_callback(sd.stop)
    stop_hotkey.start()

    vm = VoiceStateMachine(
        on_command=handle_voice_command,
        on_session_end=clear_pending_interrupt,
        on_turn_metrics=record_turn_metrics,
        on_status_change=_on_status_change,
        is_confirmation_fn=lambda: bool(last_turn_meta.get("paused_for_approval", False)),
        session_manager=session_manager,
        on_cancel_pending=cancel_pending_only,
        on_thread_change=_sync_thread,
        on_emergency_stop=_handle_tray_stop,
        on_speaking_change=_on_speaking_change,
        pause_event=pause_event,
        shutdown_event=shutdown_event,
    )
    register_stop_callback(vm.ducker.restore)

    if use_island and qt_app is not None and qt_timer_cls is not None:
        try:
            island = DynamicIslandController(
                on_listen=vm.trigger_manual_listen,
                on_stop=vm.trigger_ui_stop,
                on_toggle_pause=_handle_tray_pause,
                on_confirm=lambda: vm.submit_ui_confirmation("confirm"),
                on_cancel=lambda: vm.submit_ui_confirmation("cancel"),
                on_new_session=vm.start_new_session_from_ui,
                on_select_session=vm.switch_session_from_ui,
                list_sessions_fn=lambda: session_manager.list_sessions(
                    limit=8,
                    include_archived=False,
                ),
            )
            vm._on_audio_level = island.on_audio_level
            status_hub.subscribe(island.on_status_update)
            island.on_status_update(status_hub.snapshot)
            island.start()
        except Exception as exc:  # noqa: BLE001 - graceful fallback to Tkinter pill
            print(f"[warn] Dynamic Island init failed ({type(exc).__name__}): {exc}")
            island = None
            use_island = False
            use_pill = (
                bool(config.UI_STATUS_PILL_ENABLED)
                and not cli_args.no_pill
                and not cli_args.headless
            )

    if use_pill:
        pill = StatusPillWindow()
        status_hub.subscribe(pill.on_status_update)
        pill.start()

    print(
        f"[{config.APP_NAME}] Starting voice agent "
        f"(llm: {llm_provider}/{llm_model}, wake word: '{config.WAKE_WORD}')..."
    )
    voice_thread: threading.Thread | None = None
    prev_sigint = signal.getsignal(signal.SIGINT)
    try:
        if use_island and island is not None and qt_app is not None and qt_timer_cls is not None:
            def _handle_sigint(_signum: int, _frame: Any) -> None:
                print("\n[info] Shutting down voice agent...")
                shutdown_event.set()
                request_stop()

            signal.signal(signal.SIGINT, _handle_sigint)
            voice_thread = threading.Thread(
                target=vm.run_forever,
                name="sentineldesk-voice-loop",
                daemon=True,
            )
            voice_thread.start()

            heartbeat = qt_timer_cls()
            heartbeat.setInterval(150)

            def _check_shutdown() -> None:
                if shutdown_event.is_set() or (voice_thread is not None and not voice_thread.is_alive()):
                    heartbeat.stop()
                    qt_app.quit()

            heartbeat.timeout.connect(_check_shutdown)
            heartbeat.start()
            qt_app.exec()
        else:
            vm.run_forever()
    except KeyboardInterrupt:
        print("\n[info] Shutting down voice agent...")
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        shutdown_event.set()
        request_stop()
        if voice_thread is not None and voice_thread.is_alive():
            voice_thread.join(timeout=3.0)
        vm.ducker.restore()
        clear_pending_interrupt()
        stop_hotkey.stop()
        unregister_stop_callback(vm.ducker.restore)
        unregister_stop_callback(sd.stop)
        close_browser_session()
        if island is not None:
            island.close()
        if pill is not None:
            pill.close()
        if tray is not None:
            tray.stop()
        if mcp_bridge is not None:
            mcp_bridge.close()
        checkpoint_conn.close()


if __name__ == "__main__":
    main()