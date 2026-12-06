"""Central configuration loader for Antinous using pydantic-settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM backend selection
    llm_backend: Literal["groq", "ollama", "fake"] = Field(
        default="fake",
        alias="LLM_BACKEND",
    )

    # Groq configuration (model name must be supplied via .env when using groq)
    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model: str = Field(default="", alias="GROQ_MODEL")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        alias="GROQ_BASE_URL",
    )

    # Ollama configuration
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        alias="OLLAMA_BASE_URL",
    )
    ollama_model: str = Field(default="llama3.2:3b", alias="OLLAMA_MODEL")

    # LLM inference, retry, rate-limit, and budget controls
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_seed: int | None = Field(default=42, alias="LLM_SEED")
    llm_timeout_seconds: float = Field(default=60.0, alias="LLM_TIMEOUT_SECONDS")
    # Cap on generated tokens per call. Small models at temperature 0 can loop on a
    # repeated phrase; without a cap such a call runs until the timeout.
    llm_max_tokens: int = Field(default=512, alias="LLM_MAX_TOKENS")
    llm_max_retries: int = Field(default=4, alias="LLM_MAX_RETRIES")
    llm_rpm_limit: int = Field(default=25, alias="LLM_RPM_LIMIT")
    max_llm_calls: int = Field(default=500, alias="MAX_LLM_CALLS")

    # Disk cache & local model caches (kept inside project folder on D:)
    cache_enabled: bool = Field(default=True, alias="CACHE_ENABLED")
    cache_db_path: Path = Field(
        default=Path("results/llm_cache.sqlite"),
        alias="CACHE_DB_PATH",
    )
    cache_dir: Path = Field(
        default=Path(".cache"),
        alias="ANTINOUS_CACHE_DIR",
    )

    # Paths and sandbox defaults (used from Phase 1 onward)
    results_dir: Path = Field(default=Path("results"), alias="RESULTS_DIR")
    sandbox_db_path: Path = Field(
        default=Path("results/sandbox.sqlite"),
        alias="SANDBOX_DB_PATH",
    )
    chroma_persist_dir: Path = Field(
        default=Path("chroma_data"),
        alias="CHROMA_PERSIST_DIR",
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    use_pi_classifier: bool = Field(default=False, alias="USE_PI_CLASSIFIER")

    def model_post_init(self, __context: object) -> None:
        """Redirect Hugging Face, Sentence-Transformers, and PyTorch caches to project drive."""
        base = self.resolve_path(self.cache_dir)
        cache_vars = {
            "HF_HOME": base / "huggingface",
            "HUGGINGFACE_HUB_CACHE": base / "huggingface" / "hub",
            "SENTENCE_TRANSFORMERS_HOME": base / "sentence_transformers",
            "TORCH_HOME": base / "torch",
        }
        for env_key, target_dir in cache_vars.items():
            target_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(env_key, str(target_dir))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths against the project root (Windows-safe)."""
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path

    def active_model_name(self) -> str:
        """Return the configured model identifier for the active backend."""
        if self.llm_backend == "groq":
            return self.groq_model.strip()
        if self.llm_backend == "ollama":
            return self.ollama_model.strip()
        return "fake-deterministic-v1"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the settings cache and reload from environment/`.env`."""
    get_settings.cache_clear()
    return get_settings()
