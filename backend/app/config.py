"""Runtime settings, read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/groundedrag"))
    # "openai", "anthropic" or "fake" (offline, deterministic; used by tests and CI)
    chat_provider: str = field(default_factory=lambda: _env("CHAT_PROVIDER", "fake"))
    # "openai" or "fake". Anthropic has no embeddings endpoint, so pair it with OpenAI embeddings.
    embed_provider: str = field(default_factory=lambda: _env("EMBED_PROVIDER", "fake"))
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "gpt-4o-mini"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", "gpt-4o-mini"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "text-embedding-3-small"))
    embed_dim: int = field(default_factory=lambda: int(_env("EMBED_DIM", "1536")))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))
    admin_token: str = field(default_factory=lambda: _env("ADMIN_TOKEN", "change-me"))
    chunk_words: int = field(default_factory=lambda: int(_env("CHUNK_WORDS", "220")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "40")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    cors_origins: str = field(default_factory=lambda: _env("CORS_ORIGINS", "http://localhost:5173"))


def get_settings() -> Settings:
    return Settings()
