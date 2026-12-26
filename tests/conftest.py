import pytest

from sentineldesk import config
from sentineldesk.brain import fallback as fallback_module
from sentineldesk.context import workstation as workstation_module
from sentineldesk.mcp.bridge import MCPBridge
from sentineldesk.safety import emergency_stop
from sentineldesk.tools import (
    browser_tools,
    coding_fallback,
    coding_tools,
    gmail_tools,
    os_tools,
)


@pytest.fixture(autouse=True)
def _block_live_external_services(monkeypatch, tmp_path):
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

    def _blocked_mcp_connect(self):
        raise RuntimeError(
            "Live MCP server connections are blocked in pytest. "
            "Mock MCPBridge._create_mcp_client or MCPBridge.connect."
        )

    def _blocked_ollama_fallback(*_args, **_kwargs):
        raise RuntimeError(
            "Live Ollama fallback connections are blocked in pytest. "
            "Mock fallback_module._create_ollama_fallback_llm or pass fallback_factory."
        )

    def _blocked_win32_scroll(*_args, **_kwargs):
        raise RuntimeError(
            "Live Win32 scroll blocked in pytest. Mock os_tools._send_win32_wheel_scroll."
        )

    monkeypatch.setattr(gmail_tools, "_get_gmail_service", _blocked_gmail)
    monkeypatch.setattr(config, "GMAIL_DRY_RUN", False, raising=False)
    monkeypatch.setattr(config, "RECORD_CASSETTES", False, raising=False)
    monkeypatch.setattr(config, "MCP_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "FALLBACK_LLM_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "UI_TRAY_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "UI_STATUS_PILL_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "UI_ISLAND_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "BARGE_IN_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "MULTI_AGENT_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "HISTORY_DB_PATH", tmp_path / "isolated_history.db", raising=False)
    monkeypatch.setattr(config, "CHECKPOINTS_DB", tmp_path / "isolated_checkpoints.db", raising=False)
    monkeypatch.setattr(MCPBridge, "connect", _blocked_mcp_connect)
    monkeypatch.setattr(fallback_module, "_create_ollama_fallback_llm", _blocked_ollama_fallback)
    monkeypatch.setattr(workstation_module, "get_foreground_window_info", lambda: ("", ""))
    monkeypatch.setattr(os_tools, "_send_win32_wheel_scroll", _blocked_win32_scroll)
    monkeypatch.setattr(browser_tools, "_get_browser_session", _blocked_browser)
    monkeypatch.setattr(coding_tools, "_run_external_agent_process", _blocked_coding_cli)
    monkeypatch.setattr(coding_fallback, "_build_coding_llm", _blocked_coding_llm)
    browser_tools.reset_snapshot_state()
    emergency_stop.clear_stop()
    yield
    browser_tools.reset_snapshot_state()
    emergency_stop.clear_stop()