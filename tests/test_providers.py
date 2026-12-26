import pytest

from sentineldesk.brain import graph as graph_module
from sentineldesk.brain.providers import (
    _should_omit_temperature,
    normalize_message_text,
    resolve_llm_model,
    resolve_llm_provider,
    resolve_stt_model,
    resolve_stt_provider,
)
from sentineldesk.config import Secrets


def _make_secrets(**kwargs) -> Secrets:
    return Secrets(_env_file=None, **kwargs)


def test_auto_selects_first_configured_llm_provider():
    assert resolve_llm_provider(_make_secrets(groq_api_key="gsk-test")) == "groq"
    assert resolve_llm_provider(_make_secrets(openai_api_key="sk-test")) == "openai"
    assert resolve_llm_provider(_make_secrets(gemini_api_key="gm-test")) == "gemini"
    assert resolve_llm_provider(_make_secrets(google_api_key="gg-test")) == "gemini"


def test_explicit_provider_and_model_overrides():
    sec = _make_secrets(
        groq_api_key="gsk-test",
        gemini_api_key="gm-test",
        llm_provider="gemini",
        llm_model="gemini-4-hydrogen",
        coding_model="gemini-3.6-flash",
    )
    provider = resolve_llm_provider(sec)
    assert provider == "gemini"
    assert resolve_llm_model(provider, role="router", secrets=sec) == "gemini-4-hydrogen"
    assert resolve_llm_model(provider, role="coding", secrets=sec) == "gemini-3.6-flash"


def test_custom_base_url_enables_openai_compatible_without_key():
    sec = _make_secrets(
        llm_base_url="http://localhost:11434/v1",
        llm_model="llama3.2",
    )
    provider = resolve_llm_provider(sec)
    assert provider == "openai"
    assert resolve_llm_model(provider, role="router", secrets=sec) == "llama3.2"


def test_missing_keys_and_invalid_provider_raise_clear_errors():
    with pytest.raises(RuntimeError, match="No LLM API key found"):
        resolve_llm_provider(_make_secrets())

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        resolve_llm_provider(_make_secrets(groq_api_key="gsk-test", llm_provider="openai"))

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        resolve_llm_provider(_make_secrets(groq_api_key="gsk-test", llm_provider="unknown"))


def test_stt_provider_and_model_resolution():
    sec_groq = _make_secrets(groq_api_key="gsk-test")
    assert resolve_stt_provider(sec_groq) == "groq"
    assert resolve_stt_model("groq", sec_groq) == "whisper-large-v3-turbo"

    sec_openai = _make_secrets(
        openai_api_key="sk-test",
        stt_provider="openai",
        stt_model="whisper-1",
    )
    assert resolve_stt_provider(sec_openai) == "openai"
    assert resolve_stt_model("openai", sec_openai) == "whisper-1"

    with pytest.raises(RuntimeError, match="No STT API key found"):
        resolve_stt_provider(_make_secrets(gemini_api_key="gm-test"))


def test_normalize_message_text_flattens_content_blocks():
    assert normalize_message_text("  Hello world  ") == "Hello world"
    blocks = [
        {"type": "text", "text": "CPU is at 12 percent."},
        {"type": "image_url", "image_url": "ignored"},
        "All systems normal.",
    ]
    assert normalize_message_text(blocks) == "CPU is at 12 percent. All systems normal."


def test_omits_temperature_for_modern_gemini_models():
    assert _should_omit_temperature("gemini", "gemini-3.6-flash") is True
    assert _should_omit_temperature("gemini", "gemini-3.5-flash-lite") is True
    assert _should_omit_temperature("gemini", "gemini-4-hydrogen") is True
    assert _should_omit_temperature("openai", "gpt-4o-mini") is False
    assert _should_omit_temperature("groq", "openai/gpt-oss-20b") is False


def test_daily_quota_error_detects_all_providers():
    assert graph_module._is_daily_quota_error(RuntimeError("requests per day (RPD) exceeded"))
    assert graph_module._is_daily_quota_error(RuntimeError("Error: insufficient_quota"))
    assert graph_module._is_daily_quota_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert not graph_module._is_daily_quota_error(RuntimeError("429 Too Many Requests"))
