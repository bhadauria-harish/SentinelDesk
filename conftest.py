import pytest

from os_agent import config
from os_agent.tools import gmail_tools


@pytest.fixture(autouse=True)
def _block_live_gmail(monkeypatch):
    def _blocked():
        raise RuntimeError(
            "Live Gmail access is blocked in pytest. Mock gmail_tools._get_gmail_service or TOOL_MAP['send_email']."
        )

    monkeypatch.setattr(gmail_tools, "_get_gmail_service", _blocked)
    monkeypatch.setattr(config, "GMAIL_DRY_RUN", False, raising=False)