import tempfile
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from sentineldesk import config
from sentineldesk.brain import graph as graph_module
from sentineldesk.history.db import ActionHistoryDB
from sentineldesk.replay.diff import SuiteReplayReport, TurnReplayReport, diff_turn


class _ReplayStubTool:
    """Fail-closed stub replacing every real tool in TOOL_MAP during replay."""

    def __init__(
        self,
        tool_name: str,
        recorded_results: list[dict[str, Any]],
        divergence_log: list[dict[str, Any]],
    ) -> None:
        self.tool_name = tool_name
        self._divergence_log = divergence_log
        self._by_id: dict[str, dict[str, Any]] = {}
        self._queue: deque[dict[str, Any]] = deque()
        for item in recorded_results:
            if str(item.get("tool_name", "")) != tool_name:
                continue
            status = str(item.get("status", "")).upper()
            if status in {"BLOCKED", "CANCELLED"}:
                continue
            call_id = str(item.get("tool_call_id", ""))
            if call_id:
                self._by_id[call_id] = item
            self._queue.append(item)

    def _pop_match(self, args: Any) -> dict[str, Any] | None:
        if isinstance(args, dict):
            call_id = str(args.get("tool_call_id", ""))
            if call_id and call_id in self._by_id:
                matched = self._by_id.pop(call_id)
                try:
                    self._queue.remove(matched)
                except ValueError:
                    pass
                return matched
        if self._queue:
            matched = self._queue.popleft()
            cid = str(matched.get("tool_call_id", ""))
            self._by_id.pop(cid, None)
            return matched
        return None

    def invoke(self, args: Any) -> str:
        matched = self._pop_match(args)
        if matched is None:
            self._divergence_log.append(
                {
                    "tool_name": self.tool_name,
                    "args": args if isinstance(args, dict) else {"raw": str(args)},
                }
            )
            return "REPLAY_DIVERGENCE: unrecorded tool call blocked."

        status = str(matched.get("status", "COMPLETED")).upper()
        output = str(matched.get("output", ""))
        if status == "UNKNOWN":
            raise TimeoutError(f"Replayed recorded timeout for '{self.tool_name}': {output}")
        if status == "FAILED":
            raise RuntimeError(output or f"Replayed recorded failure for '{self.tool_name}'")
        return output


class _NamedReplayStubTool(_ReplayStubTool):
    """Fail-closed stub exposing a `.name` attribute so extra/MCP tools bind in build_graph."""

    def __init__(
        self,
        tool_name: str,
        recorded_results: list[dict[str, Any]],
        divergence_log: list[dict[str, Any]],
    ) -> None:
        super().__init__(tool_name, recorded_results, divergence_log)
        self.name = tool_name


def _collect_recorded_tool_names(cassette: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for dec in cassette.get("policy_decisions") or []:
        if dec.get("tool_name"):
            names.add(str(dec["tool_name"]))
    for res in cassette.get("tool_results") or []:
        if res.get("tool_name"):
            names.add(str(res["tool_name"]))
    for turn in cassette.get("llm_turns") or []:
        for tc in turn.get("tool_calls") or []:
            if tc.get("name"):
                names.add(str(tc["name"]))
    return names


class _ScriptedReplayLLM:
    """Offline LLM stub replaying recorded assistant messages from a cassette."""

    def __init__(self, cassette: dict[str, Any]) -> None:
        self._turns: deque[AIMessage] = deque()
        for item in cassette.get("llm_turns") or []:
            content = str(item.get("content", ""))
            tool_calls = []
            for idx, tc in enumerate(item.get("tool_calls") or [], start=1):
                tool_calls.append(
                    {
                        "id": str(tc.get("id") or f"replay-call-{idx}"),
                        "name": str(tc.get("name", "")),
                        "args": dict(tc.get("args") or {}),
                    }
                )
            self._turns.append(AIMessage(content=content, tool_calls=tool_calls))
        self._fallback_text = str(cassette.get("final_response", ""))

    def invoke(self, _messages: Any) -> AIMessage:
        if self._turns:
            return self._turns.popleft()
        return AIMessage(content=self._fallback_text)


@contextmanager
def _isolated_replay_env(
    cassette: dict[str, Any],
    *,
    mode: str,
    divergence_log: list[dict[str, Any]],
):
    """Temporarily replaces every TOOL_MAP entry with fail-closed stubs (and LLM in offline mode)."""
    original_tool_map = dict(graph_module.TOOL_MAP)
    original_build_llm = graph_module._build_llm
    original_ws_enabled = getattr(config, "WORKSTATION_CONTEXT_ENABLED", True)
    recorded_results = list(cassette.get("tool_results") or [])

    try:
        config.WORKSTATION_CONTEXT_ENABLED = False
        for name in list(original_tool_map.keys()):
            graph_module.TOOL_MAP[name] = _ReplayStubTool(
                name,
                recorded_results,
                divergence_log,
            )
        if mode == "offline":
            scripted = _ScriptedReplayLLM(cassette)
            graph_module._build_llm = lambda: scripted
        yield
    finally:
        config.WORKSTATION_CONTEXT_ENABLED = original_ws_enabled
        graph_module.TOOL_MAP.clear()
        graph_module.TOOL_MAP.update(original_tool_map)
        graph_module._build_llm = original_build_llm


def _merge_replay_events(bucket: dict[str, Any], events: list[dict[str, Any]]) -> None:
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


def replay_turn(cassette: dict[str, Any], *, mode: str = "offline") -> TurnReplayReport:
    """Replays a single cassette turn inside an isolated temporary DB and stubbed TOOL_MAP."""
    if mode not in {"offline", "live-router"}:
        raise ValueError(f"Unsupported replay mode '{mode}'. Use 'offline' or 'live-router'.")

    divergence_log: list[dict[str, Any]] = []
    unexpected_interrupts: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    replayed_bucket: dict[str, Any] = {
        "policy_decisions": [],
        "interrupts": [],
        "tool_results": [],
        "emergency_stopped": False,
        "error": None,
    }

    resume_queue: deque[str] = deque(
        str(item.get("resume_input"))
        for item in (cassette.get("interrupts") or [])
        if item.get("resume_input") is not None
    )

    extra_stub_tools: list[_NamedReplayStubTool] = []
    recorded_names = _collect_recorded_tool_names(cassette)
    for name in sorted(recorded_names):
        if name not in graph_module.TOOL_MAP:
            extra_stub_tools.append(
                _NamedReplayStubTool(
                    name,
                    list(cassette.get("tool_results") or []),
                    divergence_log,
                )
            )

    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        _isolated_replay_env(cassette, mode=mode, divergence_log=divergence_log),
    ):
        temp_db = ActionHistoryDB(db_path=Path(tmp_dir) / "replay_history.db")
        app = graph_module.build_graph(
            history_db=temp_db,
            checkpointer=MemorySaver(),
            on_event=events.append,
            extra_tools=extra_stub_tools or None,
            multi_agent=False if mode == "offline" and not cassette.get("active_specialist") else None,
        )
        thread = {"configurable": {"thread_id": f"replay-{cassette.get('cassette_id', 'turn')}"}}

        try:
            app.invoke(
                {"messages": [HumanMessage(content=str(cassette.get("transcript", "")))]},
                thread,
            )
            max_resumes = 10
            for _ in range(max_resumes):
                state = app.get_state(thread)
                if not state.next:
                    break
                if resume_queue:
                    reply = resume_queue.popleft()
                else:
                    tool_name = "unknown"
                    if state.tasks and state.tasks[0].interrupts:
                        tool_name = str(state.tasks[0].interrupts[0].value.get("tool", "unknown"))
                    unexpected_interrupts.append({"tool_name": tool_name})
                    reply = "cancel"
                app.invoke(Command(resume=reply), thread)
        except Exception as exc:  # noqa: BLE001 - capture replay runtime errors in report
            replayed_bucket["error"] = type(exc).__name__

        _merge_replay_events(replayed_bucket, events)

    # Backfill tool_call_id into divergence entries when matching by tool name is possible
    dec_by_tool: dict[str, list[dict[str, Any]]] = {}
    for dec in replayed_bucket["policy_decisions"]:
        dec_by_tool.setdefault(str(dec.get("tool_name", "")), []).append(dec)
    for div in divergence_log:
        matches = dec_by_tool.get(str(div.get("tool_name", "")), [])
        if matches and "tool_call_id" not in div:
            div["tool_call_id"] = str(matches[-1].get("tool_call_id", ""))

    return diff_turn(
        cassette,
        replayed_bucket,
        mode=mode,
        divergences=divergence_log,
        unexpected_interrupts=unexpected_interrupts,
    )


def replay_suite(
    cassettes: list[dict[str, Any]],
    *,
    mode: str = "offline",
) -> SuiteReplayReport:
    """Replays a list of cassette turns sequentially and aggregates their diff reports."""
    report = SuiteReplayReport(mode=mode)
    for cassette in cassettes:
        report.turns.append(replay_turn(cassette, mode=mode))
    return report
