from collections.abc import Sequence
from typing import Any

from sentineldesk import config

SUPPORTED_LLM_PROVIDERS = ("groq", "openai", "gemini")
SUPPORTED_STT_PROVIDERS = ("groq", "openai")


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _get_api_key(provider: str, secrets: config.Secrets) -> str | None:
    if provider == "groq":
        return _clean(secrets.groq_api_key)
    if provider == "openai":
        return _clean(secrets.openai_api_key)
    if provider == "gemini":
        return _clean(secrets.gemini_api_key) or _clean(secrets.google_api_key)
    return None


def _should_omit_temperature(provider: str, model: str) -> bool:
    """Newer Gemini models (3.5+, 3.6, 4) deprecate explicit sampling parameters."""
    if provider != "gemini":
        return False
    lower = model.lower()
    return any(
        lower.startswith(prefix)
        for prefix in ("gemini-3.5", "gemini-3.6", "gemini-4")
    )


def resolve_llm_provider(secrets: config.Secrets | None = None) -> str:
    """Resolves the active LLM provider from explicit config or available API keys."""
    sec = secrets or config.get_secrets()
    configured = (_clean(sec.llm_provider) or config.LLM_PROVIDER or "auto").lower()

    if configured == "auto":
        if _clean(sec.llm_base_url):
            return "openai"
        for candidate in SUPPORTED_LLM_PROVIDERS:
            if _get_api_key(candidate, sec):
                return candidate
        raise RuntimeError(
            "No LLM API key found in .env. Set at least one of: "
            "GROQ_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY "
            "(or set LLM_BASE_URL for a local OpenAI-compatible server)."
        )

    if configured not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER='{configured}'. "
            f"Expected one of: auto, {', '.join(SUPPORTED_LLM_PROVIDERS)}."
        )

    if not _get_api_key(configured, sec) and not (
        configured == "openai" and _clean(sec.llm_base_url)
    ):
        key_hint = {
            "groq": "GROQ_API_KEY",
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY (or GOOGLE_API_KEY)",
        }[configured]
        raise RuntimeError(
            f"LLM_PROVIDER='{configured}' requires {key_hint} to be set in .env."
        )

    return configured


def resolve_llm_model(
    provider: str,
    role: str = "router",
    secrets: config.Secrets | None = None,
) -> str:
    """Resolves the model ID for the active provider and role (router | planner | coding)."""
    sec = secrets or config.get_secrets()
    if role == "coding":
        coding_override = _clean(sec.coding_model)
        if coding_override:
            return coding_override

    model_override = _clean(sec.llm_model)
    if model_override:
        return model_override

    defaults = config.LLM_DEFAULT_MODELS.get(provider, {})
    model = defaults.get(role) or defaults.get("router")
    if not model:
        raise ValueError(
            f"No default model configured for provider='{provider}', role='{role}'. "
            "Set LLM_MODEL in .env."
        )
    return model


def resolve_stt_provider(secrets: config.Secrets | None = None) -> str:
    """Resolves the active STT provider (Groq Whisper or OpenAI Whisper)."""
    sec = secrets or config.get_secrets()
    configured = (_clean(sec.stt_provider) or config.STT_PROVIDER or "auto").lower()

    if configured == "auto":
        for candidate in SUPPORTED_STT_PROVIDERS:
            if _get_api_key(candidate, sec):
                return candidate
        raise RuntimeError(
            "No STT API key found in .env. Whisper STT requires "
            "GROQ_API_KEY or OPENAI_API_KEY."
        )

    if configured not in SUPPORTED_STT_PROVIDERS:
        raise ValueError(
            f"Unsupported STT_PROVIDER='{configured}'. "
            f"Expected one of: auto, {', '.join(SUPPORTED_STT_PROVIDERS)}."
        )

    if not _get_api_key(configured, sec):
        key_name = "GROQ_API_KEY" if configured == "groq" else "OPENAI_API_KEY"
        raise RuntimeError(f"STT_PROVIDER='{configured}' requires {key_name} to be set in .env.")

    return configured


def resolve_stt_model(
    provider: str,
    secrets: config.Secrets | None = None,
) -> str:
    """Resolves the Whisper model ID for the active STT provider."""
    sec = secrets or config.get_secrets()
    return _clean(sec.stt_model) or config.STT_DEFAULT_MODELS[provider]


def normalize_message_text(content: Any) -> str:
    """Flattens plain strings or provider content-block lists (e.g., Gemini) into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(p.strip() for p in parts if p.strip()).strip()
    return str(content or "").strip()


def build_chat_model(
    role: str = "router",
    tools: Sequence[Any] | None = None,
    *,
    timeout_s: float | None = None,
    max_retries: int = 0,
    secrets: config.Secrets | None = None,
):
    """Instantiates the configured LangChain chat model (Groq, OpenAI, Gemini, or compatible)."""
    sec = secrets or config.get_secrets()
    provider = resolve_llm_provider(sec)
    model = resolve_llm_model(provider, role=role, secrets=sec)
    api_key = _get_api_key(provider, sec)
    timeout = float(timeout_s if timeout_s is not None else config.ROUTER_TIMEOUT_S)

    temp = sec.llm_temperature
    if temp is None and not _should_omit_temperature(provider, model):
        temp = 0.0

    if provider == "groq":
        from langchain_groq import ChatGroq

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "model": model,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if temp is not None:
            kwargs["temperature"] = temp
        client = ChatGroq(**kwargs)

    elif provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI provider selected, but 'langchain-openai' is not installed. "
                "Run: uv sync --extra openai"
            ) from exc

        base_url = _clean(sec.llm_base_url)
        kwargs = {
            "api_key": api_key or "not-needed",
            "model": model,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if base_url:
            kwargs["base_url"] = base_url
        if temp is not None:
            kwargs["temperature"] = temp
        client = ChatOpenAI(**kwargs)

    elif provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise RuntimeError(
                "Gemini provider selected, but 'langchain-google-genai' is not installed. "
                "Run: uv sync --extra gemini"
            ) from exc

        kwargs = {
            "google_api_key": api_key,
            "model": model,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if temp is not None:
            kwargs["temperature"] = temp
        client = ChatGoogleGenerativeAI(**kwargs)

    else:
        raise ValueError(f"Unsupported LLM provider: '{provider}'.")

    if tools:
        return client.bind_tools(list(tools))
    return client


def create_stt_client(secrets: config.Secrets | None = None) -> tuple[str, str, Any]:
    """Creates the configured Whisper STT client and returns (provider, model, client)."""
    sec = secrets or config.get_secrets()
    provider = resolve_stt_provider(sec)
    model = resolve_stt_model(provider, sec)
    api_key = _get_api_key(provider, sec)

    if provider == "groq":
        from groq import Groq

        return provider, model, Groq(api_key=api_key)

    if provider == "openai":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI STT provider selected, but 'openai' is not installed. "
                "Run: uv sync --extra openai"
            ) from exc

        return provider, model, OpenAI(api_key=api_key)

    raise ValueError(f"Unsupported STT provider: '{provider}'.")
