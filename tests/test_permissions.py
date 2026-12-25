from sentineldesk.policy.permissions import PermissionLevel, evaluate_policy


def test_undeclared_tool_is_blocked():
    decision = evaluate_policy("run_powershell", {"cmd": "rm -rf /"})
    assert decision.level == PermissionLevel.BLOCKED
    assert not decision.allowed


def test_auto_tool_runs_without_confirmation():
    decision = evaluate_policy("open_application", {"app_name": "Calculator"})
    assert decision.level == PermissionLevel.AUTO
    assert decision.allowed
    assert not decision.requires_confirmation


def test_irreversible_tool_requires_confirmation():
    decision = evaluate_policy("send_email", {"recipient": "a@b.com"})
    assert decision.level == PermissionLevel.DUAL_APPROVAL
    assert decision.allowed
    assert decision.requires_confirmation


def test_unsafe_url_escalates_to_blocked():
    decision = evaluate_policy("open_url", {"url": "file:///C:/Windows/System32"})
    assert decision.level == PermissionLevel.BLOCKED
    assert not decision.allowed

    safe = evaluate_policy("open_url", {"url": "https://youtube.com"})
    assert safe.allowed