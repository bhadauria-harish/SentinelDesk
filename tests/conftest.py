import pytest

from os_agent import config
from os_agent.tools import browser_tools, gmail_tools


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

    monkeypatch.setattr(gmail_tools, "_get_gmail_service", _blocked_gmail)
    monkeypatch.setattr(config, "GMAIL_DRY_RUN", False, raising=False)
    monkeypatch.setattr(browser_tools, "_get_browser_session", _blocked_browser)
    browser_tools.reset_snapshot_state()
    yield
    browser_tools.reset_snapshot_state()