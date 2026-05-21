"""Centralized configuration loaded from environment variables.

Uses `pydantic-settings` so validation, defaults, and `.env` loading are all
declarative. All other modules import their settings from here so we have one
place to look when changing models, paths, or limits.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Values are read from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    nebius_api_key: SecretStr = Field(
        description="Nebius Token Factory API key.",
    )
    nebius_base_url: str = Field(
        default="https://api.studio.nebius.com/v1/",
        description="OpenAI-compatible base URL for Nebius Token Factory.",
    )
    agent_model: str = Field(
        default="meta-llama/Llama-3.3-70B-Instruct",
        description="Model used for the tool-calling ReAct loop.",
    )
    router_model: str = Field(
        default="Qwen/Qwen3-30B-A3B-Instruct-2507",
        description="Smaller model used for the query-classification step.",
    )
    max_iterations: int = Field(
        default=12,
        ge=1,
        description="Maximum agent LLM iterations before the graceful fallback.",
    )
    checkpoint_db_path: Path = Field(
        default=Path("./agent_memory.db"),
        description="SQLite file where conversation checkpoints are persisted.",
    )
    profile_dir: Path = Field(
        default=Path("./profiles"),
        description="Directory where per-user profile JSON files are stored.",
    )


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Load (and cache) the runtime settings."""
    return Settings()  # type: ignore[call-arg]
