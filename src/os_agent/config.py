from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Cloud APIs
    groq_api_key: str = Field(..., min_length=1)

    # Models
    stt_model: str = "whisper-large-v3-turbo"
    router_model: str = "openai/gpt-oss-20b"
    planner_model: str = "openai/gpt-oss-120b"

    # Voice Timers (seconds)
    primary_listen_timeout: float = Field(default=10.0, gt=0)
    final_listen_timeout: float = Field(default=5.0, gt=0)
    followup_window: float = Field(default=6.0, gt=0)
    duck_volume_level: float = Field(default=0.15, ge=0.0, le=1.0)

    # Paths
    audio_assets_dir: Path = Path("assets/audio")
    gmail_credentials_path: Path = Path("credentials/credentials.json")
    gmail_token_path: Path = Path("credentials/token.json")
    vision_gaps_log: Path = Path("logs/vision_gaps.jsonl")


@lru_cache
def get_settings() -> Settings:
    return Settings()