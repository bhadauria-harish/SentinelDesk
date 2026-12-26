import ipaddress
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_VALID_TRANSPORTS = frozenset({"stdio", "http", "sse"})
_SHELL_INTERP_RE = re.compile(r"[;&|`$<>]")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _expand_env_vars(value: Any, *, allow_missing: bool = False) -> Any:
    """Expands `${ENV_VAR}` placeholders from `os.environ` without logging values."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if var_name not in os.environ:
                if allow_missing:
                    return ""
                raise ValueError(f"Missing required environment variable '${{{var_name}}}'.")
            return os.environ[var_name]

        return _ENV_VAR_RE.sub(_replace, value)
    if isinstance(value, dict):
        return {str(k): _expand_env_vars(v, allow_missing=allow_missing) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(item, allow_missing=allow_missing) for item in value]
    return value


def _validate_mcp_url(url: str, server_name: str) -> str:
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(
            f"MCP server '{server_name}': URL must use http:// or https:// with a valid host."
        )

    host = parsed.hostname.strip().lower().rstrip(".")
    if host in _LOOPBACK_HOSTS:
        return url.strip()

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return url.strip()

    if ip.is_loopback:
        return url.strip()
    if ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        raise ValueError(
            f"MCP server '{server_name}': blocked non-loopback private/link-local IP host '{host}'."
        )
    return url.strip()


def _validate_stdio_config(server_name: str, raw: dict[str, Any], *, allow_missing_env: bool) -> dict[str, Any]:
    command = raw.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError(f"MCP server '{server_name}': stdio transport requires a non-empty string 'command'.")
    clean_cmd = command.strip()
    if _SHELL_INTERP_RE.search(clean_cmd):
        raise ValueError(
            f"MCP server '{server_name}': shell interpolation characters are not allowed in 'command'."
        )

    raw_args = raw.get("args", [])
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise ValueError(f"MCP server '{server_name}': 'args' must be a list of strings.")

    expanded_args = _expand_env_vars(raw_args, allow_missing=allow_missing_env)
    conn: dict[str, Any] = {
        "transport": "stdio",
        "command": clean_cmd,
        "args": expanded_args,
    }
    raw_env = raw.get("env")
    if raw_env is not None:
        if not isinstance(raw_env, dict):
            raise ValueError(f"MCP server '{server_name}': 'env' must be an object mapping strings.")
        conn["env"] = {
            str(k): str(v)
            for k, v in _expand_env_vars(raw_env, allow_missing=allow_missing_env).items()
        }
    return conn


def _validate_http_config(
    server_name: str,
    transport: str,
    raw: dict[str, Any],
    *,
    allow_missing_env: bool,
) -> dict[str, Any]:
    raw_url = raw.get("url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError(
            f"MCP server '{server_name}': '{transport}' transport requires a non-empty string 'url'."
        )
    expanded_url = _expand_env_vars(raw_url, allow_missing=allow_missing_env)
    valid_url = _validate_mcp_url(expanded_url, server_name)
    conn: dict[str, Any] = {
        "transport": transport,
        "url": valid_url,
    }
    raw_headers = raw.get("headers")
    if raw_headers is not None:
        if not isinstance(raw_headers, dict):
            raise ValueError(f"MCP server '{server_name}': 'headers' must be an object.")
        conn["headers"] = {
            str(k): str(v)
            for k, v in _expand_env_vars(raw_headers, allow_missing=allow_missing_env).items()
        }
    return conn


def load_mcp_connections(
    config_path: Path,
    *,
    allow_missing_env: bool = False,
) -> dict[str, dict[str, Any]]:
    """Loads and validates enabled MCP server connections from JSON without logging secrets."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"MCP config file not found: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in MCP config {path}: {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("servers"), dict):
        raise TypeError(f"MCP config {path} must contain a top-level 'servers' object.")

    connections: dict[str, dict[str, Any]] = {}
    for server_name, raw_cfg in payload["servers"].items():
        if not isinstance(server_name, str) or not _SERVER_NAME_RE.match(server_name):
            raise ValueError(
                f"Invalid MCP server name {server_name!r}; allowed characters are letters, digits, '_' and '-'."
            )
        if not isinstance(raw_cfg, dict):
            raise TypeError(f"MCP server '{server_name}': config must be an object.")

        transport = str(raw_cfg.get("transport", "")).strip().lower()
        if transport not in _VALID_TRANSPORTS:
            raise ValueError(
                f"MCP server '{server_name}': unsupported transport {transport!r}. "
                f"Expected one of {sorted(_VALID_TRANSPORTS)}."
            )

        enabled = raw_cfg.get("enabled", True)
        if not isinstance(enabled, bool):
            raise TypeError(f"MCP server '{server_name}': 'enabled' must be a boolean.")
        if not enabled:
            continue

        if transport == "stdio":
            connections[server_name] = _validate_stdio_config(
                server_name,
                raw_cfg,
                allow_missing_env=allow_missing_env,
            )
        else:
            connections[server_name] = _validate_http_config(
                server_name,
                transport,
                raw_cfg,
                allow_missing_env=allow_missing_env,
            )

    return connections
