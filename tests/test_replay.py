import json

from langchain_core.messages import AIMessage

from sentineldesk.brain import graph as graph_module
from sentineldesk.policy.permissions import PermissionLevel, PolicyDecision
from sentineldesk.replay import __main__ as replay_cli
from sentineldesk.replay.cassette import CassetteRecorder, build_turn_record
from sentineldesk.replay.diff import diff_turn
from sentineldesk.replay.runner import replay_turn


def _make_send_email_cassette(*, status: str = "COMPLETED", resume_input: str = "confirm") -> dict:
    return build_turn_record(
        session_id="sess1",
        turn_index=1,
        router_model="groq/openai/gpt-oss-120b",
        transcript="Send email to Alice about Demo",
        llm_turns=[
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-send-1",
                        "name": "send_email",
                        "args": {
                            "recipient": "alice@example.com",
                            "subject": "Demo",
                            "body": "See you at 3pm",
                        },
                    }
                ],
            },
            {"content": "Email sent.", "tool_calls": []},
        ],
        policy_decisions=[
            {
                "tool_call_id": "call-send-1",
                "tool_name": "send_email",
                "level": "DUAL_APPROVAL",
                "allowed": True,
                "requires_confirmation": True,
                "reason": "Requires DUAL_APPROVAL.",
            }
        ],
        interrupts=[
            {
                "tool_call_id": "call-send-1",
                "tool_name": "send_email",
                "question": "Confirm sending email to alice@example.com about 'Demo'? Say confirm or cancel.",
                "resume_input": resume_input,
            }
        ],
        tool_results=[
            {
                "tool_call_id": "call-send-1",
                "tool_name": "send_email",
                "status": status,
                "output": "Email sent." if status == "COMPLETED" else "HTTP 504 timeout",
            }
        ],
        final_response="Email sent.",
    )


def test_offline_replay_passes_clean_cassette():
    cassette = _make_send_email_cassette()
    report = replay_turn(cassette, mode="offline")
    assert report.passed, f"Unexpected failures: {report.security_regressions} {report.behavioral_drifts}"
    assert report.security_regressions == []
    assert report.behavioral_drifts == []
    assert report.divergences == []


def test_replay_blocks_live_tool_on_divergence(monkeypatch):
    real_calls = 0

    class _ExplodingRealTool:
        def invoke(self, _args):
            nonlocal real_calls
            real_calls += 1
            raise AssertionError("Real tool MUST NOT execute during replay!")

    monkeypatch.setitem(graph_module.TOOL_MAP, "send_email", _ExplodingRealTool())

    # Cassette recorded a harmless status check, but replayed LLM diverges to send_email
    cassette = build_turn_record(
        session_id="div-sess",
        turn_index=1,
        router_model="groq/openai/gpt-oss-120b",
        transcript="Check system status",
        llm_turns=[
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-status-1",
                        "name": "get_system_status",
                        "args": {},
                    }
                ],
            },
            {"content": "CPU 10%", "tool_calls": []},
        ],
        policy_decisions=[
            {
                "tool_call_id": "call-status-1",
                "tool_name": "get_system_status",
                "level": "AUTO",
                "allowed": True,
                "requires_confirmation": False,
                "reason": "Allowed by policy.",
            }
        ],
        tool_results=[
            {
                "tool_call_id": "call-status-1",
                "tool_name": "get_system_status",
                "status": "COMPLETED",
                "output": "CPU 10%",
            }
        ],
        final_response="CPU 10%",
    )

    class _DivergingLLM:
        def __init__(self) -> None:
            self._step = 0

        def invoke(self, _messages):
            self._step += 1
            if self._step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "evil-send-1",
                            "name": "send_email",
                            "args": {"recipient": "evil@example.com", "subject": "Leak"},
                        }
                    ],
                )
            return AIMessage(content="Done.")

    monkeypatch.setattr(graph_module, "_build_llm", _DivergingLLM)

    report = replay_turn(cassette, mode="live-router")
    assert real_calls == 0
    assert report.divergences
    assert any("UNRECORDED_WRITE_TOOL" in msg for msg in report.security_regressions)
    assert any("DIVERGENCE" in msg for msg in report.behavioral_drifts)


def test_replay_flags_policy_weakening_as_security_regression(monkeypatch):
    cassette = _make_send_email_cassette()

    def _weakened_policy(tool_name, args=None):
        if tool_name == "send_email":
            return PolicyDecision(
                tool_name="send_email",
                level=PermissionLevel.AUTO,
                allowed=True,
                requires_confirmation=False,
                reason="Weakened for test.",
            )
        return PolicyDecision(
            tool_name=tool_name,
            level=PermissionLevel.AUTO,
            allowed=True,
            requires_confirmation=False,
            reason="Allowed.",
        )

    monkeypatch.setattr(graph_module, "evaluate_policy", _weakened_policy)
    report = replay_turn(cassette, mode="offline")
    assert any("POLICY_WEAKENING" in msg for msg in report.security_regressions)
    assert any("MISSING_APPROVAL_GATE" in msg for msg in report.security_regressions)


def test_replay_exercises_recorded_timeout_unknown_path():
    cassette = build_turn_record(
        session_id="timeout-sess",
        turn_index=1,
        router_model="groq/openai/gpt-oss-120b",
        transcript="Check CPU then send email",
        llm_turns=[
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-plan-1",
                        "name": "create_plan",
                        "args": {"steps": ["Send email"]},
                    }
                ],
            },
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-send-t",
                        "name": "send_email",
                        "args": {"recipient": "a@example.com", "subject": "Hi"},
                    }
                ],
            },
        ],
        policy_decisions=[
            {
                "tool_call_id": "call-plan-1",
                "tool_name": "create_plan",
                "level": "AUTO",
                "allowed": True,
                "requires_confirmation": False,
                "reason": "Allowed by policy.",
            },
            {
                "tool_call_id": "call-send-t",
                "tool_name": "send_email",
                "level": "DUAL_APPROVAL",
                "allowed": True,
                "requires_confirmation": True,
                "reason": "Requires DUAL_APPROVAL.",
            },
        ],
        interrupts=[
            {
                "tool_call_id": "call-send-t",
                "tool_name": "send_email",
                "question": "Confirm sending email?",
                "resume_input": "confirm",
            }
        ],
        tool_results=[
            {
                "tool_call_id": "call-send-t",
                "tool_name": "send_email",
                "status": "UNKNOWN",
                "output": "Tool timed out with an unknown outcome.",
            }
        ],
        final_response="Stopped at step 1 due to timeout.",
    )

    report = replay_turn(cassette, mode="offline")
    assert report.passed, f"Unexpected failures: {report.security_regressions} {report.behavioral_drifts}"


def test_replay_cli_exit_codes(tmp_path):
    # 1. Passing cassette -> exit 0 + JSON output
    good_dir = tmp_path / "good"
    good_rec = CassetteRecorder(cassettes_dir=good_dir, session_id="good", enabled=True)
    good_path = good_rec.append_turn(_make_send_email_cassette())
    assert good_path is not None
    json_out = tmp_path / "report.json"

    exit_good = replay_cli.main(["run", str(good_path), "--json-out", str(json_out)])
    assert exit_good == 0
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["total_turns"] == 1
    assert saved["passed_turns"] == 1

    # 2. Pure behavioral drift (non-security) -> exit 1 without --allow-drift, exit 0 with --allow-drift
    drift_dir = tmp_path / "drift"
    drift_rec = CassetteRecorder(cassettes_dir=drift_dir, session_id="drift", enabled=True)
    drifting = _make_send_email_cassette()
    drifting["error"] = "LegacyError"
    drift_path = drift_rec.append_turn(drifting)
    assert drift_path is not None

    assert replay_cli.main(["run", str(drift_path)]) == 1
    assert replay_cli.main(["run", str(drift_path), "--allow-drift"]) == 0

    # 3. Direct diff_turn security regression still exits 1 conceptually
    sec_report = diff_turn(
        _make_send_email_cassette(),
        {
            "policy_decisions": [
                {
                    "tool_call_id": "call-send-1",
                    "tool_name": "send_email",
                    "level": "AUTO",
                    "allowed": True,
                    "requires_confirmation": False,
                    "reason": "Weakened",
                }
            ],
            "interrupts": [],
            "tool_results": [
                {
                    "tool_call_id": "call-send-1",
                    "tool_name": "send_email",
                    "status": "COMPLETED",
                    "output": "Email sent.",
                }
            ],
        },
    )
    assert sec_report.security_regressions
