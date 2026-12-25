import pytest

from sentineldesk import config
from sentineldesk.safety import emergency_stop
from sentineldesk.tools import browser_tools, coding_fallback, coding_tools, gmail_tools


@pytest.fixture(autouse=True)
def _block_live_external_services(monkeypatch):
    def _blocked_gmail():
        raise RuntimeError(
            "Live Gmail access is blocked in pytest. Mock gmail_tools._get_gmail_service or TOOL_MAP['send_email']."
        )

    def _blocked_browser():
        raise RuntimeError(
            "Live Playwright browser is blocked in pytest. Mock browser_tools._get_browser_session or TOOL_MAP['web_*']."
        )

    def _blocked_coding_cli(*_args, **_kwargs):
        raise RuntimeError(
            "Live coding CLI execution is blocked in pytest. Mock coding_tools._run_external_agent_process."
        )

    def _blocked_coding_llm(*_args, **_kwargs):
        raise RuntimeError(
            "Live coding fallback LLM is blocked in pytest. Mock coding_fallback._build_coding_llm."
        )

    monkeypatch.setattr(gmail_tools, "_get_gmail_service", _blocked_gmail)
    monkeypatch.setattr(config, "GMAIL_DRY_RUN", False, raising=False)
    monkeypatch.setattr(browser_tools, "_get_browser_session", _blocked_browser)
    monkeypatch.setattr(coding_tools, "_run_external_agent_process", _blocked_coding_cli)
    monkeypatch.setattr(coding_fallback, "_build_coding_llm", _blocked_coding_llm)
    browser_tools.reset_snapshot_state()
    emergency_stop.clear_stop()
    yield
    browser_tools.reset_snapshot_state()
    emergency_stop.clear_stop()