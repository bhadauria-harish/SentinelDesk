from sentineldesk import config
from sentineldesk.voice.speech_formatter import format_for_speech
from sentineldesk.voice.state_machine import VoiceStateMachine


def test_strips_raw_urls_and_query_strings_to_clean_host():
    raw = (
        "Opened https://github.com/bhadauria-harish/SentinelDesk/issues/12?tab=1&sort=new "
        "and checked [SentinelDesk](https://github.com/bhadauria-harish/SentinelDesk) "
        "(https://example.com/redundant/link)."
    )
    spoken = format_for_speech(raw)
    assert "https" not in spoken.lower()
    assert "tab=1" not in spoken
    assert "issues/12" not in spoken
    assert "github.com" in spoken
    assert "SentinelDesk" in spoken
    assert "example.com" not in spoken
    assert "()" not in spoken


def test_replaces_fenced_code_blocks_and_code_only_messages():
    mixed = "Here is the fix:\n```python\ndef foo(x):\n    return {x: [1, 2]}\n```\nDone!"
    spoken_mixed = format_for_speech(mixed)
    assert "def foo" not in spoken_mixed
    assert "return" not in spoken_mixed
    assert "Here is the fix:" in spoken_mixed
    assert "Done!" in spoken_mixed

    code_only = "```python\nprint('hello')\n```"
    assert format_for_speech(code_only) == "I've printed the code snippet on screen."


def test_simplifies_windows_and_posix_paths_to_basename():
    raw = (
        r"Updated C:\Users\bhada\Desktop\SentinelDesk\src\config.py "
        "and compared with /home/alice/projects/app/settings.yaml."
    )
    spoken = format_for_speech(raw)
    assert "C:\\Users" not in spoken
    assert "/home/alice" not in spoken
    assert "config.py" in spoken
    assert "settings.yaml" in spoken


def test_strips_markdown_tables_headings_and_untrusted_tags():
    raw = (
        '<untrusted_web_content>\n'
        "## Summary\n"
        "| Name | Status |\n"
        "| --- | --- |\n"
        "| **Tests** | `passed` |\n"
        "---\n"
        "- *All* checks green.\n"
        "</untrusted_web_content>"
    )
    spoken = format_for_speech(raw)
    assert "untrusted_web_content" not in spoken
    assert "|" not in spoken
    assert "**" not in spoken
    assert "`" not in spoken
    assert "##" not in spoken
    assert "---" not in spoken
    assert "Summary" in spoken
    assert "Tests" in spoken
    assert "passed" in spoken
    assert "All checks green." in spoken


def test_caps_long_responses_on_sentence_boundaries():
    raw = (
        "First sentence gives the summary. "
        "Second sentence lists another detail. "
        "Third sentence confirms the result. "
        "Fourth sentence is extra detail that should stay on screen. "
        "Fifth sentence is also extra."
    )
    spoken = format_for_speech(raw, max_sentences=3, max_chars=420)
    assert "First sentence" in spoken
    assert "Third sentence" in spoken
    assert "Fourth sentence" not in spoken
    assert "Full details are on screen." in spoken


def test_confirmation_prompt_preserves_target_and_question():
    prompt = (
        "Confirm sending email to alice.smith@example.com about "
        "'Quarterly Architecture Review and Security Audit Results for SentinelDesk v2.0'? "
        "This includes references to **updated policies** and `permissions.py` for "
        "https://github.com/bhadauria-harish/SentinelDesk/pull/42?diff=split. "
        "Please carefully review every detail before approving this irreversible action. "
        "Say confirm or cancel."
    )
    spoken = format_for_speech(prompt, max_sentences=1, max_chars=80, is_confirmation=True)
    assert "alice.smith@example.com" in spoken
    assert "permissions.py" in spoken
    assert "github.com" in spoken
    assert "https" not in spoken.lower()
    assert "diff=split" not in spoken
    assert "**" not in spoken
    assert "`" not in spoken
    assert "Say confirm or cancel." in spoken
    assert "Full details are on screen." not in spoken


def test_voice_state_machine_speaks_sanitized_text_without_mutating_display(monkeypatch, capsys):
    monkeypatch.setattr(config, "SPEECH_SANITIZER_ENABLED", True)
    spoken_seen: list[str] = []

    class _FakeAudioIO:
        def speak(self, text: str) -> float:
            spoken_seen.append(text)
            return 0.12

    display_raw = (
        r"Saved **report** to C:\Users\bhada\Desktop\SentinelDesk\src\config.py "
        "and opened https://github.com/bhadauria-harish/SentinelDesk/issues/1?x=2."
    )
    vm = object.__new__(VoiceStateMachine)
    vm.on_command = lambda _t: display_raw
    vm.on_turn_metrics = None
    vm._on_status_change = None
    vm._status_observers = []
    vm._is_confirmation_fn = lambda: False
    vm.audio_io = _FakeAudioIO()

    vm._handle_command("show report", 0.3)

    stdout = capsys.readouterr().out
    assert f"[agent] {display_raw}" in stdout
    assert len(spoken_seen) == 1
    assert "https" not in spoken_seen[0].lower()
    assert "C:\\Users" not in spoken_seen[0]
    assert "**" not in spoken_seen[0]
    assert "config.py" in spoken_seen[0]
    assert "github.com" in spoken_seen[0]
