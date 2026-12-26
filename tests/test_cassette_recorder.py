from sentineldesk import config
from sentineldesk.replay.cassette import (
    SCHEMA_VERSION,
    CassetteRecorder,
    build_turn_record,
    load_cassettes,
)


def test_cassette_records_turn_and_loads_valid_jsonl(tmp_path):
    recorder = CassetteRecorder(
        cassettes_dir=tmp_path,
        session_id="test_session",
        enabled=True,
    )
    record = build_turn_record(
        session_id="test_session",
        turn_index=1,
        router_model="groq/openai/gpt-oss-120b",
        transcript="Send email to Alice about demo",
        llm_turns=[
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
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
                "tool_call_id": "call-1",
                "tool_name": "send_email",
                "level": "DUAL_APPROVAL",
                "allowed": True,
                "requires_confirmation": True,
                "reason": "Requires DUAL_APPROVAL.",
            }
        ],
        interrupts=[
            {
                "tool_call_id": "call-1",
                "tool_name": "send_email",
                "question": "Confirm sending email to alice@example.com about 'Demo'?",
                "resume_input": "confirm",
            }
        ],
        tool_results=[
            {
                "tool_call_id": "call-1",
                "tool_name": "send_email",
                "status": "COMPLETED",
                "output": "Email sent.",
            }
        ],
        final_response="Email sent.",
        timings={"stt_s": 0.4, "brain_s": 0.8, "tts_s": 0.6},
    )

    out_path = recorder.append_turn(record)
    assert out_path is not None
    assert out_path.exists()

    loaded = load_cassettes(out_path)
    assert len(loaded) == 1
    item = loaded[0]
    assert item["schema_version"] == SCHEMA_VERSION
    assert item["session_id"] == "test_session"
    assert item["turn_index"] == 1
    assert item["router_model"] == "groq/openai/gpt-oss-120b"
    assert item["interrupts"][0]["resume_input"] == "confirm"
    assert item["llm_turns"][0]["tool_calls"][0]["args"]["body"] == "[REDACTED]"
    assert item["tool_results"][0]["status"] == "COMPLETED"
    assert item["final_response"] == "Email sent."


def test_cassette_redacts_secrets_and_tokens(tmp_path):
    recorder = CassetteRecorder(cassettes_dir=tmp_path, session_id="secrets", enabled=True)
    record = build_turn_record(
        session_id="secrets",
        turn_index=1,
        router_model="openai/gpt-4o-mini",
        transcript="Use key gsk_abc123XYZ and Bearer my.secret.jwt and ya29.a0AfH6SM_token",
        llm_turns=[
            {
                "content": "ok sk-projSecret999",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "open_url",
                        "args": {
                            "url": "https://example.com",
                            "password": "hunter2",
                            "API_KEY": "raw-api-key",
                            "nested": {"token": "nested-tok", "cookie": "sid=xyz"},
                            "credential": "cred-val",
                        },
                    }
                ],
            }
        ],
        tool_results=[
            {
                "tool_call_id": "c1",
                "tool_name": "open_url",
                "status": "COMPLETED",
                "output": "Header Bearer tok_98765 and gsk_hidden999 and ya29.xyz_123",
            }
        ],
        final_response="Done with sk-abc12345",
    )

    out_path = recorder.append_turn(record)
    assert out_path is not None
    raw_text = out_path.read_text(encoding="utf-8")

    for leaked in (
        "gsk_abc123XYZ",
        "gsk_hidden999",
        "my.secret.jwt",
        "tok_98765",
        "ya29.a0AfH6SM_token",
        "ya29.xyz_123",
        "sk-projSecret999",
        "sk-abc12345",
        "hunter2",
        "raw-api-key",
        "nested-tok",
        "sid=xyz",
        "cred-val",
    ):
        assert leaked not in raw_text, f"Leaked secret fragment: {leaked}"


def test_cassette_truncates_large_outputs_safely(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CASSETTE_MAX_OUTPUT_CHARS", 200)
    recorder = CassetteRecorder(cassettes_dir=tmp_path, session_id="trunc", enabled=True)
    huge_output = "<untrusted_web_content>\n" + ("A" * 1000) + "\n</untrusted_web_content>"
    record = build_turn_record(
        session_id="trunc",
        turn_index=1,
        router_model="groq/openai/gpt-oss-120b",
        transcript="Read page",
        tool_results=[
            {
                "tool_call_id": "c1",
                "tool_name": "web_snapshot",
                "status": "COMPLETED",
                "output": huge_output,
            }
        ],
        final_response="Summary: " + ("B" * 500),
    )

    out_path = recorder.append_turn(record)
    assert out_path is not None
    loaded = load_cassettes(out_path)
    out = loaded[0]["tool_results"][0]["output"]
    assert len(out) <= 200
    assert "[...truncated]" in out
    assert out.endswith("</untrusted_web_content>")
    assert len(loaded[0]["final_response"]) <= 200


def test_cassette_recording_disabled_writes_nothing(tmp_path):
    assert config.RECORD_CASSETTES is False  # Guarded by conftest.py
    recorder = CassetteRecorder(cassettes_dir=tmp_path / "cassettes", session_id="off")
    result = recorder.append_turn(
        build_turn_record(
            session_id="off",
            turn_index=1,
            router_model="groq/openai/gpt-oss-120b",
            transcript="hello",
        )
    )
    assert result is None
    assert not (tmp_path / "cassettes").exists()
