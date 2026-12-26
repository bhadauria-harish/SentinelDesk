import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

# Timing stage keys emitted by VoiceStateMachine._handle_command() into logs/turn_latency.jsonl.
KNOWN_STAGE_KEYS: tuple[str, ...] = (
    "vad_wait_s",
    "stt_s",
    "supervisor_s",
    "brain_s",
    "tts_first_audio_s",
    "tts_s",
    "est_start_s",
    "turn_wall_s",
)


def _nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """Computes the deterministic nearest-rank percentile (matching evals/run_heldout.py)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[idx]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def profile_latency_log(
    log_path: Path,
    *,
    last: int | None = None,
    model: str | None = None,
    exclude_errors: bool = False,
) -> dict[str, Any]:
    """Parses a JSONL turn latency log and returns percentile stage timings and turn counters."""
    path = Path(log_path)
    if not path.exists():
        return {
            "log_path": str(path),
            "exists": False,
            "skipped_lines": 0,
            "total_turns": 0,
            "percentile_method": "nearest_rank",
            "stages": {},
            "counters": {
                "confirmation_replies": 0,
                "approvals_paused": 0,
                "emergency_stops": 0,
                "error_count": 0,
                "error_rate": 0.0,
            },
            "top_tools": [],
        }

    records: list[dict[str, Any]] = []
    skipped_lines = 0
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            skipped_lines += 1
            continue
        if not isinstance(parsed, dict):
            skipped_lines += 1
            continue
        records.append(parsed)

    if model is not None:
        needle = model.strip().lower()
        records = [
            rec for rec in records if str(rec.get("router_model", "")).strip().lower() == needle
        ]

    if exclude_errors:
        records = [rec for rec in records if not rec.get("error")]

    if last is not None and last >= 0:
        records = records[-last:] if last > 0 else []

    stage_values: dict[str, list[float]] = {}
    tool_counts: Counter[str] = Counter()
    confirmation_replies = 0
    approvals_paused = 0
    emergency_stops = 0
    error_count = 0

    for rec in records:
        for key, value in rec.items():
            if (key in KNOWN_STAGE_KEYS or key.endswith("_s")) and _is_number(value):
                stage_values.setdefault(key, []).append(float(value))

        if rec.get("was_confirmation_reply"):
            confirmation_replies += 1
        if rec.get("paused_for_approval"):
            approvals_paused += 1
        if rec.get("emergency_stopped"):
            emergency_stops += 1
        if rec.get("error"):
            error_count += 1

        tools = rec.get("tools")
        if isinstance(tools, list):
            for tool_name in tools:
                if tool_name:
                    tool_counts[str(tool_name)] += 1

    ordered_keys = [
        *[k for k in KNOWN_STAGE_KEYS if k in stage_values],
        *sorted(k for k in stage_values if k not in KNOWN_STAGE_KEYS),
    ]
    stages: dict[str, dict[str, Any]] = {}
    for key in ordered_keys:
        vals = stage_values[key]
        stages[key] = {
            "count": len(vals),
            "p50": round(_nearest_rank_percentile(vals, 0.50), 3),
            "p95": round(_nearest_rank_percentile(vals, 0.95), 3),
            "max": round(max(vals), 3),
        }

    total_turns = len(records)
    error_rate = round(error_count / total_turns, 4) if total_turns else 0.0
    top_tools = [{"tool": name, "count": count} for name, count in tool_counts.most_common(5)]

    return {
        "log_path": str(path),
        "exists": True,
        "skipped_lines": skipped_lines,
        "total_turns": total_turns,
        "percentile_method": "nearest_rank",
        "stages": stages,
        "counters": {
            "confirmation_replies": confirmation_replies,
            "approvals_paused": approvals_paused,
            "emergency_stops": emergency_stops,
            "error_count": error_count,
            "error_rate": error_rate,
        },
        "top_tools": top_tools,
    }


def format_latency_report(summary: dict[str, Any]) -> str:
    """Formats a latency profile dictionary into an aligned terminal table."""
    if not summary.get("exists"):
        return f"No latency log found at {summary.get('log_path')}."

    total = int(summary.get("total_turns", 0))
    skipped = int(summary.get("skipped_lines", 0))
    if total == 0:
        msg = f"Latency log at {summary.get('log_path')} has 0 matching turns."
        if skipped:
            msg += f" (skipped {skipped} malformed line(s))"
        return msg

    lines = [
        (
            f"Latency Profile: {summary['log_path']} "
            f"(turns={total}, skipped_lines={skipped}, method={summary['percentile_method']})"
        ),
        "",
        f"  {'Stage':<14} {'Count':>6} {'P50 (s)':>9} {'P95 (s)':>9} {'Max (s)':>9}",
        f"  {'-' * 14} {'-' * 6} {'-' * 9} {'-' * 9} {'-' * 9}",
    ]
    for stage, stats in (summary.get("stages") or {}).items():
        lines.append(
            f"  {stage:<14} {stats['count']:>6} {stats['p50']:>9.3f} "
            f"{stats['p95']:>9.3f} {stats['max']:>9.3f}"
        )

    c = summary["counters"]
    lines.extend(
        [
            "",
            (
                f"  Confirmations: {c['confirmation_replies']} | "
                f"Approvals paused: {c['approvals_paused']} | "
                f"Emergency stops: {c['emergency_stops']} | "
                f"Errors: {c['error_count']} ({c['error_rate'] * 100:.1f}%)"
            ),
        ]
    )

    top_tools = summary.get("top_tools") or []
    if top_tools:
        tool_str = ", ".join(f"{t['tool']} ({t['count']})" for t in top_tools)
        lines.append(f"  Top tools: {tool_str}")

    return "\n".join(lines)
