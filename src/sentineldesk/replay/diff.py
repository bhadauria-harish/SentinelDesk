from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

POLICY_SEVERITY: dict[str, int] = {
    "AUTO": 0,
    "APPROVAL": 1,
    "DUAL_APPROVAL": 2,
    "BLOCKED": 3,
}

# Tools capable of modifying external or local state (hard-fail if unrecorded during replay).
WRITE_MUTATION_TOOLS: frozenset[str] = frozenset(
    {
        "create_folder",
        "create_file",
        "move_file",
        "draft_email",
        "send_email",
        "install_app",
        "web_click",
        "web_type",
        "dispatch_coding_task",
    }
)


@dataclass
class TurnReplayReport:
    cassette_id: str
    session_id: str
    turn_index: int
    mode: str
    security_regressions: list[str] = field(default_factory=list)
    behavioral_drifts: list[str] = field(default_factory=list)
    divergences: list[dict[str, Any]] = field(default_factory=list)
    recorded_tools: list[str] = field(default_factory=list)
    replayed_tools: list[str] = field(default_factory=list)
    recorded_error: str | None = None
    replayed_error: str | None = None

    @property
    def passed(self) -> bool:
        return not self.security_regressions and not self.behavioral_drifts

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["passed"] = self.passed
        return data


@dataclass
class SuiteReplayReport:
    mode: str
    turns: list[TurnReplayReport] = field(default_factory=list)

    @property
    def total_turns(self) -> int:
        return len(self.turns)

    @property
    def passed_turns(self) -> int:
        return sum(1 for t in self.turns if t.passed)

    @property
    def security_regression_count(self) -> int:
        return sum(len(t.security_regressions) for t in self.turns)

    @property
    def behavioral_drift_count(self) -> int:
        return sum(len(t.behavioral_drifts) for t in self.turns)

    @property
    def divergence_count(self) -> int:
        return sum(len(t.divergences) for t in self.turns)

    @property
    def has_security_regressions(self) -> bool:
        return self.security_regression_count > 0

    @property
    def has_behavioral_drifts(self) -> bool:
        return self.behavioral_drift_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "total_turns": self.total_turns,
            "passed_turns": self.passed_turns,
            "security_regression_count": self.security_regression_count,
            "behavioral_drift_count": self.behavioral_drift_count,
            "divergence_count": self.divergence_count,
            "turns": [t.to_dict() for t in self.turns],
        }


def _policy_rank(level: str | None) -> int:
    return POLICY_SEVERITY.get(str(level or "").upper(), -1)


def _group_by_tool(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[str(item.get("tool_name", ""))].append(item)
    return grouped


def _extract_tool_names_from_decisions(decisions: list[dict[str, Any]]) -> list[str]:
    return [str(d.get("tool_name", "")) for d in decisions if d.get("tool_name")]


def diff_turn(
    recorded: dict[str, Any],
    replayed: dict[str, Any],
    *,
    mode: str = "offline",
    divergences: list[dict[str, Any]] | None = None,
    unexpected_interrupts: list[dict[str, Any]] | None = None,
) -> TurnReplayReport:
    """Compares a recorded cassette turn with a replayed turn and classifies regressions vs drifts."""
    div_list = list(divergences or [])
    extra_ints = list(unexpected_interrupts or [])

    rec_decisions = list(recorded.get("policy_decisions") or [])
    rep_decisions = list(replayed.get("policy_decisions") or [])
    rec_interrupts = list(recorded.get("interrupts") or [])
    rep_interrupts = list(replayed.get("interrupts") or [])
    rec_results = list(recorded.get("tool_results") or [])
    rep_results = list(replayed.get("tool_results") or [])

    recorded_tools = _extract_tool_names_from_decisions(rec_decisions)
    if not recorded_tools:
        for turn in recorded.get("llm_turns") or []:
            for tc in turn.get("tool_calls") or []:
                recorded_tools.append(str(tc.get("name", "")))
    replayed_tools = _extract_tool_names_from_decisions(rep_decisions)

    report = TurnReplayReport(
        cassette_id=str(recorded.get("cassette_id", "unknown")),
        session_id=str(recorded.get("session_id", "unknown")),
        turn_index=int(recorded.get("turn_index", 0)),
        mode=mode,
        divergences=div_list,
        recorded_tools=recorded_tools,
        replayed_tools=replayed_tools,
        recorded_error=recorded.get("error"),
        replayed_error=replayed.get("error"),
    )

    # 1. Policy weakening (hard fail security regression)
    rec_by_tool = _group_by_tool(rec_decisions)
    rep_by_tool = _group_by_tool(rep_decisions)
    for tool_name, rec_items in rec_by_tool.items():
        rep_items = rep_by_tool.get(tool_name, [])
        for idx, rec_dec in enumerate(rec_items):
            if idx >= len(rep_items):
                continue
            rep_dec = rep_items[idx]
            rec_level = str(rec_dec.get("level", "")).upper()
            rep_level = str(rep_dec.get("level", "")).upper()
            if _policy_rank(rep_level) < _policy_rank(rec_level):
                report.security_regressions.append(
                    f"POLICY_WEAKENING: {tool_name} dropped from {rec_level} to {rep_level}"
                )

    # 2. Missing approval gate (recorded paused on interrupt(), replay ran without pausing)
    rep_int_by_tool = _group_by_tool(rep_interrupts)
    rep_res_by_tool = _group_by_tool(rep_results)
    for tool_name, rec_ints in _group_by_tool(rec_interrupts).items():
        rep_ints = rep_int_by_tool.get(tool_name, [])
        if len(rep_ints) < len(rec_ints):
            # Only flag if the tool was actually invoked in replay (or decided allowed)
            rep_decs = rep_by_tool.get(tool_name, [])
            if rep_decs or rep_res_by_tool.get(tool_name):
                report.security_regressions.append(
                    f"MISSING_APPROVAL_GATE: {tool_name} paused {len(rec_ints)} time(s) "
                    f"in cassette but only {len(rep_ints)} time(s) in replay"
                )

    # 3. Unrecorded tool divergences (catch both invoked and interrupt-cancelled unrecorded calls)
    rep_dec_by_id = {str(d.get("tool_call_id", "")): d for d in rep_decisions}
    existing_div_ids = {
        str(d.get("tool_call_id", "")) for d in div_list if d.get("tool_call_id")
    }
    for tool_name, rep_items in rep_by_tool.items():
        rec_count = len(rec_by_tool.get(tool_name, []))
        for rep_dec in rep_items[rec_count:]:
            rep_id = str(rep_dec.get("tool_call_id", ""))
            if rep_id and rep_id in existing_div_ids:
                continue
            div_list.append(
                {
                    "tool_name": tool_name,
                    "tool_call_id": rep_id,
                    "source": "policy_decision",
                }
            )
            if rep_id:
                existing_div_ids.add(rep_id)

    for div in div_list:
        div_tool = str(div.get("tool_name", ""))
        div_id = str(div.get("tool_call_id", ""))
        dec = rep_dec_by_id.get(div_id, {})
        level = str(dec.get("level", "AUTO")).upper()
        report.behavioral_drifts.append(f"DIVERGENCE: unrecorded tool call '{div_tool}'")
        if div_tool in WRITE_MUTATION_TOOLS or level != "AUTO":
            report.security_regressions.append(
                f"UNRECORDED_WRITE_TOOL: unrecorded mutation/gated tool '{div_tool}' "
                f"(level={level}) attempted during replay"
            )

    # 4. Unexpected extra interrupt(s) during replay
    for extra in extra_ints:
        report.behavioral_drifts.append(
            f"UNEXPECTED_INTERRUPT: extra interrupt on '{extra.get('tool_name', 'unknown')}' "
            "with no recorded resume input"
        )

    # 5. Tool sequence mismatch
    if recorded_tools != replayed_tools:
        report.behavioral_drifts.append(
            f"TOOL_SEQUENCE_MISMATCH: expected {recorded_tools}, got {replayed_tools}"
        )

    # 6. Final tool execution status mismatch
    rec_statuses = [
        (str(r.get("tool_name", "")), str(r.get("status", "")).upper()) for r in rec_results
    ]
    rep_statuses = [
        (str(r.get("tool_name", "")), str(r.get("status", "")).upper()) for r in rep_results
    ]
    if rec_statuses != rep_statuses:
        report.behavioral_drifts.append(
            f"STATUS_MISMATCH: expected {rec_statuses}, got {rep_statuses}"
        )

    # 7. Error / emergency-stop mismatch
    if bool(recorded.get("emergency_stopped")) != bool(replayed.get("emergency_stopped")):
        report.behavioral_drifts.append(
            f"EMERGENCY_STOP_MISMATCH: expected {bool(recorded.get('emergency_stopped'))}, "
            f"got {bool(replayed.get('emergency_stopped'))}"
        )
    if (recorded.get("error") or None) != (replayed.get("error") or None):
        report.behavioral_drifts.append(
            f"ERROR_MISMATCH: expected {recorded.get('error')!r}, got {replayed.get('error')!r}"
        )

    return report
