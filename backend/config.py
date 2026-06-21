"""Central configuration, loaded from environment / .env.

All tunables live here so every module reads the same source of truth. Values are
validated by pydantic-settings at import time, surfacing config mistakes early.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings sourced from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ─── OpenRouter ──────────────────────────────────────────────────────────
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL"
    )
    openrouter_app_url: str = Field(default="", alias="OPENROUTER_APP_URL")
    openrouter_app_name: str = Field(default="Vendora Support Copilot", alias="OPENROUTER_APP_NAME")

    # Per-node model routing. Phase 1 only uses the generation model.
    model_cheap: str = Field(default="openai/gpt-4o-mini", alias="MODEL_CHEAP")
    model_strong: str = Field(default="openai/gpt-4o", alias="MODEL_STRONG")
    model_generation: str = Field(default="openai/gpt-4o-mini", alias="MODEL_GENERATION")

    # ─── Embeddings / re-ranking (local via fastembed) ──────────────────────
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    reranker_model: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL")
    use_reranker: bool = Field(default=True, alias="USE_RERANKER")

    # ─── Qdrant ──────────────────────────────────────────────────────────────
    # If qdrant_url is set it wins (Dockerized server); otherwise embedded local
    # mode is used at qdrant_path (no Docker required).
    qdrant_url: str = Field(default="", alias="QDRANT_URL")
    qdrant_path: str = Field(default="data/index/qdrant", alias="QDRANT_PATH")
    qdrant_collection: str = Field(default="vendora_kb", alias="QDRANT_COLLECTION")

    # ─── Postgres (Phase 3) ─────────────────────────────────────────────────
    postgres_url: str = Field(
        default="postgresql://vendora:vendora@localhost:5432/vendora", alias="POSTGRES_URL"
    )

    # ─── Retrieval tuning ────────────────────────────────────────────────────
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")
    retrieve_top_k: int = Field(default=20, alias="RETRIEVE_TOP_K")
    final_top_k: int = Field(default=5, alias="FINAL_TOP_K")

    # ─── Paths ───────────────────────────────────────────────────────────────
    docs_dir: str = Field(default="data/docs", alias="DOCS_DIR")
    index_dir: str = Field(default="data/index", alias="INDEX_DIR")

    @property
    def chunks_path(self) -> str:
        """Where the chunk corpus (for BM25 + lookups) is persisted."""
        return f"{self.index_dir}/chunks.jsonl"

    @property
    def use_qdrant_server(self) -> bool:
        return bool(self.qdrant_url.strip())


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read once per process)."""
    return Settings()
