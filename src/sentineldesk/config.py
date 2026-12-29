from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# App identity & project root
APP_NAME = "SentinelDesk"
BASE_DIR = Path(__file__).resolve().parents[2]

# Default models per provider (user can override any of these in .env)
STT_MODEL = "whisper-large-v3-turbo"
ROUTER_MODEL = "openai/gpt-oss-120b"
PLANNER_MODEL = "openai/gpt-oss-120b"
TTS_VOICE = "en-US-JennyNeural"

LLM_PROVIDER = "auto"  # "auto" | "groq" | "openai" | "gemini"
STT_PROVIDER = "auto"  # "auto" | "groq" | "openai"

LLM_DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "groq": {
        "router": ROUTER_MODEL,
        "planner": PLANNER_MODEL,
        "coding": ROUTER_MODEL,
    },
    "openai": {
        "router": "gpt-4o-mini",
        "planner": "gpt-4o",
        "coding": "gpt-4o-mini",
    },
    "gemini": {
        "router": "gemini-3.6-flash",
        "planner": "gemini-4-hydrogen",
        "coding": "gemini-3.6-flash",
    },
}

STT_DEFAULT_MODELS: dict[str, str] = {
    "groq": STT_MODEL,
    "openai": "whisper-1",
}

# Voice Timers & Audio Settings
PRIMARY_LISTEN_TIMEOUT = 10.0  # seconds
FINAL_LISTEN_TIMEOUT = 5.0     # seconds
FOLLOWUP_WINDOW = 6.0          # seconds
CONFIRM_TIMEOUT = 20.0         # seconds to confirm/cancel protected actions
DUCK_VOLUME_LEVEL = 0.15       # 15% background volume on wake
MAX_RECORDING_SECONDS = 30.0   # Hard cap to prevent runaway recordings

# Sentence-pipelined TTS playback
TTS_PIPELINED = True
TTS_MIN_CHUNK_CHARS = 24
TTS_MAX_CHUNK_CHARS = 220

# Wake-word barge-in & quick stop commands
BARGE_IN_ENABLED = True
BARGE_IN_WAKE_THRESHOLD = 0.75   # Higher than idle threshold to resist speaker self-triggering
BARGE_IN_COOLDOWN_SECONDS = 0.4  # Ignore initial playback startup transients
BARGE_IN_MAX_CONSECUTIVE = 5     # Bound chained barge-ins per wake session

# Spoken-channel sanitizer (display logs/cassettes/state remain unmodified)
SPEECH_SANITIZER_ENABLED = True
SPEECH_MAX_SENTENCES = 3
SPEECH_MAX_CHARS = 420

# Fuzzy app & folder resolution guards (strictly within curated allowlists)
FUZZY_MATCH_MIN_SCORE = 80.0
FUZZY_MATCH_MIN_MARGIN = 10.0
FUZZY_MATCH_MIN_QUERY_LEN = 3

# Live workstation context & indexed browser control
WORKSTATION_CONTEXT_ENABLED = True
WORKSTATION_TITLE_MAX_CHARS = 140
WEB_SNAPSHOT_MAX_INDEXED_ITEMS = 30
WEB_CONTEXT_PREVIEW_ITEMS = 8

# Paths
# Directories
AUDIO_ASSETS_DIR = BASE_DIR / "assets" / "audio"
MODELS_DIR = BASE_DIR / "assets" / "models"
CREDENTIALS_DIR = BASE_DIR / "credentials"
LOGS_DIR = BASE_DIR / "logs"
DATA_DIR = BASE_DIR / "data"

# Audio assets
YES_SIR_WAV = AUDIO_ASSETS_DIR / "yes_sir.wav"
ANY_WORK_WAV = AUDIO_ASSETS_DIR / "any_work.wav"

# Logs & storage
VISION_GAPS_LOG = LOGS_DIR / "vision_gaps.jsonl"
LATENCY_LOG = LOGS_DIR / "turn_latency.jsonl"
HISTORY_DB_PATH = DATA_DIR / "history.db"
CHECKPOINTS_DB = DATA_DIR / "checkpoints.db"
CHECKPOINT_STRICT_MSGPACK = True

# Persistent SQLite session & thread manager
SESSION_IDLE_TIMEOUT_MINUTES = 15
SESSION_NEW_ON_STARTUP = True
SESSION_TITLE_MAX_CHARS = 60
SESSION_LIST_DEFAULT_LIMIT = 15

# Multi-agent specialist orchestra (Supervisor -> system/web/comms/dev/direct/multi)
MULTI_AGENT_ENABLED = True
SUPERVISOR_MAX_TOKENS = 24
GRAPH_MAX_TOOL_ROUNDS = 6
GRAPH_RECURSION_LIMIT = 20
MCP_SERVER_DOMAINS: dict[str, str] = {
    "github": "dev",
    "git": "dev",
    "calendar": "comms",
    "gmail": "comms",
    "slack": "comms",
    "browser": "web",
}

# Deterministic replay cassettes (gitignored under data/)
CASSETTES_DIR = DATA_DIR / "cassettes"
RECORD_CASSETTES = True
CASSETTE_MAX_OUTPUT_CHARS = 4000

# Policy-gated MCP Tool Bridge (opt-in; configure via data/mcp_servers.json)
MCP_ENABLED = True  # Opt-in until user places data/mcp_servers.json
MCP_CONFIG_PATH = DATA_DIR / "mcp_servers.json"
MCP_TOOL_TIMEOUT_SECONDS = 25.0
MCP_MAX_OUTPUT_CHARS = 6000

# Gmail API
GMAIL_CREDENTIALS_FILE = CREDENTIALS_DIR / "gmail_credentials.json"
GMAIL_TOKEN_FILE = CREDENTIALS_DIR / "gmail_token.json"
GMAIL_TIMEOUT_S = 15.0
GMAIL_MAX_UNREAD = 5
GMAIL_MAX_BODY_CHARS = 2000

# Router retry / timeout guardrails (single retry layer in graph.py)
ROUTER_TIMEOUT_S = 15.0
ROUTER_MAX_RETRIES = 2
ROUTER_RETRY_MAX_WAIT_S = 5.0

# Approved folders for Phase 4 local file tools
APPROVED_FOLDERS = [
    Path.home() / "Desktop",
    Path.home() / "Documents",
    Path.home() / "Downloads",
]

# Audio Capture (openWakeWord + Silero VAD standard)
SAMPLE_RATE = 16000
CHANNELS = 1
WAKE_CHUNK_SIZE = 1280  # 80ms at 16 kHz
MIC_DEVICE_INDEX = 3

# Optional local Ollama fallback router (uses existing OpenAI-compatible LLM_BASE_URL path)
FALLBACK_LLM_ENABLED = False
FALLBACK_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
FALLBACK_OLLAMA_MODEL = "qwen2.5:7b"
FALLBACK_LLM_TIMEOUT_SECONDS = 25.0
GROQ_FAILOVER_COOLDOWN_SECONDS = 60.0

# Optional Windows system tray, Dynamic Island (PySide6), and legacy floating status pill
UI_TRAY_ENABLED = True
UI_STATUS_PILL_ENABLED = True
UI_ISLAND_ENABLED = True
UI_ISLAND_TOP_MARGIN = 6
UI_ISLAND_ANIMATION_MS = 220
UI_ISLAND_WAVEFORM_FPS = 20

# Wake Word
# Built-in openWakeWord models: "hey_jarvis", "alexa", "hey_mycroft", "hey_rhasspy"
# For custom "Hey buddy" / "Hello buddy", drop a trained .onnx file into assets/models/
# and set WAKE_WORD = str(MODELS_DIR / "hey_buddy.onnx") (or "hello_buddy.onnx").
WAKE_WORD = "hey_jarvis"
WAKE_WORD_THRESHOLD = 0.5


# Silero VAD Gating
VAD_CHUNK_SIZE = 512           # 32ms at 16 kHz (required by Silero VAD v5)
VAD_THRESHOLD = 0.5            # Speech probability threshold
MIN_SPEECH_DURATION = 0.35     # Seconds of speech required (blocks clicks/coughs)
END_OF_SPEECH_SILENCE = 1.0    # Trailing silence before stopping recording

# Local Dismiss Words (bypass LLM completely)
DISMISS_PHRASES = {
    "no",
    "no.",
    "nothing",
    "nothing.",
    "cancel",
    "stop",
    "stop.",
    "go to sleep",
    "never mind",
    "nevermind",
    "nevermind.",
}


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provide at least one API key (user chooses whichever provider(s) they prefer)
    groq_api_key: str | None = Field(default=None)
    openai_api_key: str | None = Field(default=None)
    gemini_api_key: str | None = Field(default=None)
    google_api_key: str | None = Field(default=None)

    # Optional user-level provider & model overrides
    llm_provider: str | None = Field(default=None)
    llm_model: str | None = Field(default=None)
    coding_model: str | None = Field(default=None)
    llm_base_url: str | None = Field(default=None)
    llm_temperature: float | None = Field(default=None)
    stt_provider: str | None = Field(default=None)
    stt_model: str | None = Field(default=None)

    # Optional local Ollama fallback overrides (OpenAI-compatible endpoint)
    fallback_llm_enabled: bool | None = Field(default=None)
    fallback_ollama_base_url: str | None = Field(default=None)
    fallback_ollama_model: str | None = Field(default=None)


@lru_cache
def get_secrets() -> Secrets:
    return Secrets()

GMAIL_DRY_RUN = True  # Set False only when you actually want to send real mail

# Browser automation (Playwright Layer 2 — hardened visible Chrome)
BROWSER_PROFILE_DIR = DATA_DIR / "browser_profile"
BROWSER_CHANNEL = "chrome"      # Uses installed Google Chrome visibly
BROWSER_TIMEOUT_S = 20.0
BROWSER_HEADLESS = False        # Visible window so you can watch every action
BROWSER_SLOW_MO_MS = 250        # Paced actions so steps are easy to follow
BROWSER_MAX_ELEMENTS = 60
BROWSER_MAX_TEXT_CHARS = 1500

# Browser security guardrails
BROWSER_BLOCK_PRIVATE_NETWORKS = True
BROWSER_APPROVE_ALL_CLICKS = False  # Set True for strict mode (confirm every click)
# Optional strict allowlist (empty = allow public web minus BROWSER_BLOCKED_DOMAINS)
BROWSER_ALLOWED_DOMAINS: tuple[str, ...] = ()
BROWSER_BLOCKED_DOMAINS: tuple[str, ...] = (
    "accounts.google.com",
    "myaccount.google.com",
    "passwords.google.com",
)

# Coding dispatcher & scoped LangGraph fallback (Step 4)
CODING_WORKSPACES: tuple[Path, ...] = (
    BASE_DIR,
)

CODING_AGENT_PRIORITY: tuple[str, ...] = ("agy", "claude", "codex")
CODING_TIMEOUT_S = 120.0
CODING_MAX_READ_LINES = 200
CODING_MAX_READ_CHARS = 6000
CODING_MAX_OUTPUT_CHARS = 4000
CODING_FALLBACK_MAX_ROUNDS = 5