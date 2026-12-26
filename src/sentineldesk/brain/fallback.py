import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from sentineldesk import config
from sentineldesk.safety.emergency_stop import is_stop_requested

_FAILOVER_TEXT_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "requests per day",
    "(rpd)",
    "tokens per day",
    "(tpd)",
    "insufficient_quota",
    "resource_exhausted",
    "quota exceeded",
    "connection error",
    "connection refused",
    "timed out",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "internal server error",
)


def is_fallback_enabled() -> bool:
    """Checks config flag first, then `.env` Secrets override (never os.getenv)."""
    if bool(getattr(config, "FALLBACK_LLM_ENABLED", False)):
        return True
    try:
        sec = config.get_secrets()
    except Exception:  # noqa: BLE001 - fall back to static config if .env unavailable
        return False
    return bool(getattr(sec, "fallback_llm_enabled", False))


def resolve_fallback_config() -> tuple[str, str, float]:
    """Returns (base_url, model, timeout_s) for the OpenAI-compatible Ollama fallback."""
    base_url = str(getattr(config, "FALLBACK_OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"))
    model = str(getattr(config, "FALLBACK_OLLAMA_MODEL", "qwen2.5:7b"))
    timeout_s = float(getattr(config, "FALLBACK_LLM_TIMEOUT_SECONDS", 25.0))
    try:
        sec = config.get_secrets()
        if getattr(sec, "fallback_ollama_base_url", None):
            base_url = str(sec.fallback_ollama_base_url).strip()
        if getattr(sec, "fallback_ollama_model", None):
            model = str(sec.fallback_ollama_model).strip()
    except Exception as exc:  # noqa: BLE001 - keep static defaults if Secrets cannot load
        print(f"[warn] Could not read fallback settings from .env ({type(exc).__name__})")
    return base_url, model, timeout_s


def _create_ollama_fallback_llm(
    tools: Sequence[Any] | None = None,
    *,
    base_url: str | None = None,
    model: str | None = None,
    timeout_s: float | None = None,
) -> Any:
    """Builds a tool-bound ChatOpenAI pointing at the local OpenAI-compatible Ollama endpoint."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Ollama fallback is enabled, but 'langchain-openai' is not installed. "
            "Run: uv sync --extra openai"
        ) from exc

    cfg_url, cfg_model, cfg_timeout = resolve_fallback_config()
    client = ChatOpenAI(
        api_key="ollama",
        base_url=base_url or cfg_url,
        model=model or cfg_model,
        temperature=0.0,
        timeout=float(timeout_s if timeout_s is not None else cfg_timeout),
        max_retries=0,
    )
    if tools:
        return client.bind_tools(list(tools))
    return client


def is_failover_eligible(exc: Exception) -> bool:
    """Classifies transient rate-limit, 5xx, timeout, and network errors eligible for failover."""
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError)):
        return False

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code == 429 or 500 <= status_code <= 599):
        return True

    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.WriteTimeout,
            httpx.RemoteProtocolError,
        ),
    ):
        return True

    cls_name = type(exc).__name__.lower()
    if any(
        token in cls_name
        for token in ("ratelimit", "timeout", "connection", "apiconnection", "internalserver")
    ):
        return True

    err_text = str(exc).lower()
    return any(marker in err_text for marker in _FAILOVER_TEXT_MARKERS)


class ResilientToolRouter:
    """Wraps any primary tool-bound LLM with optional local Ollama failover and cooldown."""

    def __init__(
        self,
        primary_llm: Any,
        *,
        primary_label: str,
        tools: Sequence[Any] | None = None,
        fallback_factory: Callable[[], Any] | None = None,
        fallback_label: str | None = None,
        cooldown_seconds: float | None = None,
        enabled_fn: Callable[[], bool] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._primary_llm = primary_llm
        self.primary_label = primary_label
        self._tools = list(tools) if tools is not None else None
        self._fallback_factory = fallback_factory
        self._fallback_label = fallback_label
        self._cooldown_s = float(
            cooldown_seconds
            if cooldown_seconds is not None
            else getattr(config, "GROQ_FAILOVER_COOLDOWN_SECONDS", 60.0)
        )
        self._enabled_fn = enabled_fn or is_fallback_enabled
        self._clock = clock or time.monotonic
        self._fallback_llm: Any | None = None
        self._failover_until: float = 0.0
        self.last_active_model: str = primary_label
        self.using_fallback: bool = False

    @property
    def fallback_label(self) -> str:
        if self._fallback_label:
            return self._fallback_label
        _, model, _ = resolve_fallback_config()
        return f"ollama/{model}"

    def _get_fallback_llm(self) -> Any:
        if self._fallback_llm is None:
            if self._fallback_factory is not None:
                self._fallback_llm = self._fallback_factory()
            else:
                self._fallback_llm = _create_ollama_fallback_llm(self._tools)
        return self._fallback_llm

    def _invoke_fallback(self, messages: Any, primary_exc: Exception | None = None) -> Any:
        try:
            fallback_llm = self._get_fallback_llm()
            response = fallback_llm.invoke(messages)
        except Exception as fb_exc:
            if primary_exc is not None:
                raise RuntimeError(
                    f"Primary LLM ({self.primary_label}) failed ({primary_exc}) "
                    f"and fallback LLM ({self.fallback_label}) also failed ({fb_exc})."
                ) from fb_exc
            raise RuntimeError(
                f"Fallback LLM ({self.fallback_label}) failed ({fb_exc})."
            ) from fb_exc

        self.last_active_model = self.fallback_label
        self.using_fallback = True
        return response

    def invoke(self, messages: Any) -> Any:
        if is_stop_requested():
            raise RuntimeError("Emergency stop requested before LLM invocation.")

        now = self._clock()
        fallback_on = bool(self._enabled_fn())

        # During outage cooldown, route immediately to fallback without hammering primary
        if fallback_on and now < self._failover_until:
            return self._invoke_fallback(messages)

        try:
            response = self._primary_llm.invoke(messages)
            self._failover_until = 0.0
            self.last_active_model = self.primary_label
            self.using_fallback = False
            return response
        except Exception as exc:
            if not fallback_on or not is_failover_eligible(exc):
                raise
            print(
                f"[warn] Primary LLM ({self.primary_label}) failed ({type(exc).__name__}); "
                f"failing over to {self.fallback_label} for {self._cooldown_s:.0f}s."
            )
            self._failover_until = self._clock() + self._cooldown_s
            return self._invoke_fallback(messages, primary_exc=exc)
