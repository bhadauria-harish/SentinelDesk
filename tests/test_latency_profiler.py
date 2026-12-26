import json

from sentineldesk.replay import __main__ as replay_cli
from sentineldesk.replay.latency import format_latency_report, profile_latency_log


def _write_jsonl(path, entries: list[object]) -> None:
    lines = [
        e if isinstance(e, str) else json.dumps(e)
        for e in entries
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_latency_profiler_percentiles_and_counters(tmp_path):
    log_file = tmp_path / "turn_latency.jsonl"
    # 5 known turns: stt_s = [0.2, 0.4, 0.6, 0.8, 1.0] -> nearest-rank p50=0.6, p95=1.0, max=1.0
    entries = [
        {
            "router_model": "openai/gpt-oss-20b",
            "vad_wait_s": 1.0,
            "stt_s": 0.2,
            "brain_s": 0.5,
            "tts_s": 0.4,
            "est_start_s": 1.7,
            "turn_wall_s": 1.1,
            "was_confirmation_reply": False,
            "paused_for_approval": True,
            "emergency_stopped": False,
            "tools": ["send_email", "draft_email"],
            "error": None,
        },
        {
            "router_model": "openai/gpt-oss-20b",
            "vad_wait_s": 1.0,
            "stt_s": 0.4,
            "brain_s": 0.6,
            "tts_s": 0.5,
            "est_start_s": 2.0,
            "turn_wall_s": 1.5,
            "was_confirmation_reply": True,
            "paused_for_approval": False,
            "emergency_stopped": False,
            "tools": ["send_email"],
            "error": None,
        },
        {
            "router_model": "openai/gpt-oss-20b",
            "vad_wait_s": 1.0,
            "stt_s": 0.6,
            "brain_s": 0.7,
            "tts_s": 0.6,
            "est_start_s": 2.3,
            "turn_wall_s": 1.9,
            "was_confirmation_reply": False,
            "paused_for_approval": False,
            "emergency_stopped": True,
            "tools": ["open_application"],
            "error": None,
        },
        {
            "router_model": "openai/gpt-oss-20b",
            "vad_wait_s": 1.0,
            "stt_s": 0.8,
            "brain_s": 0.9,
            "tts_s": 0.7,
            "est_start_s": 2.7,
            "turn_wall_s": 2.4,
            "was_confirmation_reply": False,
            "paused_for_approval": False,
            "emergency_stopped": False,
            "tools": ["open_application", "get_system_status"],
            "error": "TimeoutError",
        },
        {
            "router_model": "openai/gpt-oss-20b",
            "vad_wait_s": 1.0,
            "stt_s": 1.0,
            "brain_s": 1.2,
            "tts_s": 0.8,
            "est_start_s": 3.2,
            "turn_wall_s": 3.0,
            "was_confirmation_reply": False,
            "paused_for_approval": False,
            "emergency_stopped": False,
            "tools": ["open_application"],
            "error": None,
        },
    ]
    _write_jsonl(log_file, entries)

    summary = profile_latency_log(log_file)
    assert summary["total_turns"] == 5
    assert summary["skipped_lines"] == 0
    assert summary["stages"]["stt_s"] == {"count": 5, "p50": 0.6, "p95": 1.0, "max": 1.0}
    assert summary["stages"]["brain_s"] == {"count": 5, "p50": 0.7, "p95": 1.2, "max": 1.2}
    assert summary["counters"] == {
        "confirmation_replies": 1,
        "approvals_paused": 1,
        "emergency_stops": 1,
        "error_count": 1,
        "error_rate": 0.2,
    }
    assert summary["top_tools"][0] == {"tool": "open_application", "count": 3}
    assert summary["top_tools"][1] == {"tool": "send_email", "count": 2}

    rendered = format_latency_report(summary)
    assert "stt_s" in rendered
    assert "open_application (3)" in rendered


def test_latency_profiler_filters_last_and_model(tmp_path):
    log_file = tmp_path / "filter.jsonl"
    _write_jsonl(
        log_file,
        [
            {"router_model": "model-a", "stt_s": 1.0, "error": None, "tools": []},
            {"router_model": "model-b", "stt_s": 2.0, "error": None, "tools": []},
            {"router_model": "model-a", "stt_s": 3.0, "error": "Boom", "tools": []},
            {"router_model": "model-a", "stt_s": 4.0, "error": None, "tools": []},
        ],
    )

    by_model = profile_latency_log(log_file, model="MODEL-A")
    assert by_model["total_turns"] == 3
    assert by_model["stages"]["stt_s"]["p50"] == 3.0

    last_two = profile_latency_log(log_file, model="model-a", last=2)
    assert last_two["total_turns"] == 2
    assert last_two["stages"]["stt_s"]["max"] == 4.0

    no_errors = profile_latency_log(log_file, model="model-a", exclude_errors=True)
    assert no_errors["total_turns"] == 2
    assert no_errors["counters"]["error_count"] == 0


def test_latency_profiler_handles_missing_and_malformed_lines(tmp_path, capsys):
    missing = tmp_path / "does_not_exist.jsonl"
    assert replay_cli.main(["latency", "--log", str(missing)]) == 0
    out = capsys.readouterr().out
    assert "No latency log found" in out

    corrupt = tmp_path / "corrupt.jsonl"
    _write_jsonl(
        corrupt,
        [
            "{not valid json",
            "",
            "[1, 2, 3]",
            {"router_model": "m1", "stt_s": 0.5, "brain_s": 0.9, "tools": ["list_files"]},
        ],
    )
    assert replay_cli.main(["latency", "--log", str(corrupt), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_turns"] == 1
    assert payload["skipped_lines"] == 2
    assert payload["stages"]["stt_s"]["p50"] == 0.5
