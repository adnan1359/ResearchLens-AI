"""config.py — Centralized model configuration via environment variables.

Decouples model names, dimensions, and rate budgets from application logic.
Future deprecations require only .env changes, zero code edits.

Provider Abstraction (v2):
- Embedding and LLM providers are now pluggable via EMBEDDING_PROVIDER / LLM_PROVIDER
- Supports: gemini (default), ollama (local), openai (Groq, vLLM, OpenAI)
- All provider-specific settings prefixed for clarity
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -----------------------------------------------------------------------
    # Provider Selection (NEW — abstraction layer)
    # -----------------------------------------------------------------------
    embedding_provider: Literal["gemini", "ollama", "openai", "nvidia"] = Field(
        default="gemini",
        description="Embedding provider: gemini | ollama | openai | nvidia",
        validation_alias="EMBEDDING_PROVIDER",
    )
    llm_provider: Literal["gemini", "ollama", "openai", "nvidia"] = Field(
        default="gemini",
        description="LLM provider: gemini | ollama | openai | nvidia",
        validation_alias="LLM_PROVIDER",
    )
    llm_fallback_provider: Literal["gemini", "ollama", "openai", "nvidia"] | None = Field(
        default="openai",
        description="Fallback LLM provider when primary chain exhausted",
        validation_alias="LLM_FALLBACK_PROVIDER",
    )

    # -----------------------------------------------------------------------
    # Embedding Configuration (provider-specific)
    # -----------------------------------------------------------------------
    embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Embedding model name (provider-specific)",
        validation_alias="EMBEDDING_MODEL",
    )
    embedding_dim: int = Field(
        default=3072,
        description="Embedding vector dimension (must match model)",
        validation_alias="EMBEDDING_DIM",
    )
    embedding_batch_size: int = Field(
        default=100,
        description="Max texts per embedding request",
        validation_alias="EMBEDDING_BATCH_SIZE",
    )
    embedding_task_type_doc: str = Field(
        default="retrieval_document",
        description="Task type for document ingestion (Gemini only)",
        validation_alias="EMBEDDING_TASK_TYPE_DOC",
    )
    embedding_task_type_query: str = Field(
        default="retrieval_query",
        description="Task type for query embedding (Gemini only)",
        validation_alias="EMBEDDING_TASK_TYPE_QUERY",
    )
    embedding_timeout: float = Field(
        default=60.0,
        description="Embedding request timeout (seconds)",
        validation_alias="EMBEDDING_TIMEOUT",
    )
    embedding_max_retries: int = Field(
        default=3,
        description="Max retry attempts for embedding requests",
        validation_alias="EMBEDDING_MAX_RETRIES",
    )
    embedding_base_delay: float = Field(
        default=2.0,
        description="Base delay for embedding retry backoff",
        validation_alias="EMBEDDING_BASE_DELAY",
    )
    embedding_max_delay: float = Field(
        default=30.0,
        description="Max delay for embedding retry backoff",
        validation_alias="EMBEDDING_MAX_DELAY",
    )

    # Ollama-specific embedding settings
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama base URL",
        validation_alias="OLLAMA_BASE_URL",
    )

    # OpenAI-compatible embedding settings
    openai_base_url: str | None = Field(
        default=None,
        description="OpenAI-compatible base URL (for embeddings)",
        validation_alias="OPENAI_BASE_URL",
    )
    openai_api_key: str | None = Field(
        default=None,
        description="OpenAI-compatible API key (for embeddings)",
        validation_alias="OPENAI_API_KEY",
    )

    # NVIDIA-specific embedding settings
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="NVIDIA API base URL",
        validation_alias="NVIDIA_BASE_URL",
    )
    nvidia_api_key: str | None = Field(
        default=None,
        description="NVIDIA API key",
        validation_alias="NVIDIA_API_KEY",
    )
    # NVIDIA Nemotron embedding models:
    #   nemotron-3.5-embed-1b (2048-d) — fast, efficient
    #   nv-embedqa-e5-v5 (1024-d) — QA optimized
    #   nv-embedqa-mistral-7b-v2 (4096-d) — highest quality

    # -----------------------------------------------------------------------
    # LLM Model Chain (provider-specific)
    # -----------------------------------------------------------------------
    llm_model: str = Field(
        default="gemini-3.5-flash",
        description="Primary LLM model (provider-specific)",
        validation_alias="LLM_MODEL",
    )
    llm_model_chain: list[str] = Field(
        default=[
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-flash-latest",
        ],
        description="Ordered list of LLM models to try on rate limit / failure (Gemini chain)",
        validation_alias="LLM_MODEL_CHAIN",
    )
    llm_fallback_model: str = Field(
        default="openai/gpt-oss-20b",
        description="Fallback LLM model when primary chain exhausted",
        validation_alias="LLM_FALLBACK_MODEL",
    )
    llm_max_retries: int = Field(
        default=3,
        description="Max retry attempts per model before trying next in chain",
        validation_alias="LLM_MAX_RETRIES",
    )
    llm_base_delay: float = Field(
        default=2.0,
        description="Base delay (seconds) for exponential backoff",
        validation_alias="LLM_BASE_DELAY",
    )
    llm_max_delay: float = Field(
        default=30.0,
        description="Max delay (seconds) for exponential backoff",
        validation_alias="LLM_MAX_DELAY",
    )
    llm_timeout: float = Field(
        default=120.0,
        description="LLM request timeout (seconds)",
        validation_alias="LLM_TIMEOUT",
    )

    # Groq-specific settings (OpenAI-compatible)
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        description="Groq API base URL",
        validation_alias="GROQ_BASE_URL",
    )
    groq_api_key: str | None = Field(
        default=None,
        description="Groq API key (OpenAI-compatible)",
        validation_alias="GROQ_API_KEY",
    )

    # Ollama-specific LLM settings
    ollama_llm_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama base URL for LLM",
        validation_alias="OLLAMA_LLM_BASE_URL",
    )

    # NVIDIA-specific LLM settings
    nvidia_llm_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="NVIDIA API base URL for LLM",
        validation_alias="NVIDIA_LLM_BASE_URL",
    )
    # NVIDIA Nemotron chat models:
    #   nemotron-3.5-bolt-e4b — fast, efficient (E4B = Expert 4B params)
    #   nemotron-3.5-ultra — highest quality
    #   llama-3.1-nemotron-70b-instruct — large instruct model

    # -----------------------------------------------------------------------
    # API Keys (legacy / shared)
    # -----------------------------------------------------------------------
    gemini_api_key: str | None = Field(
        default=None,
        description="Google Gemini API key",
        validation_alias="GEMINI_API_KEY",
    )
    voyage_api_key: str | None = Field(
        default=None,
        description="Voyage AI API key (legacy)",
        validation_alias="VOYAGE_API_KEY",
    )
    s2_api_key: str | None = Field(
        default=None,
        description="Semantic Scholar API key",
        validation_alias="S2_API_KEY",
    )

    # -----------------------------------------------------------------------
    # Database / Retrieval
    # -----------------------------------------------------------------------
    db_path: str = Field(
        default="data/research.db",
        description="SQLite database path",
        validation_alias="DB_PATH",
    )
    vec_dim: int = Field(
        default=3072,
        description="Vector dimension (must match embedding_dim)",
        validation_alias="VEC_DIM",
    )
    search_top_k: int = Field(
        default=5,
        description="Top-K results for hybrid search",
        validation_alias="SEARCH_TOP_K",
    )
    search_rrf_k: int = Field(
        default=60,
        description="RRF fusion constant",
        validation_alias="SEARCH_RRF_K",
    )

    # -----------------------------------------------------------------------
    # Chunking Parameters
    # -----------------------------------------------------------------------
    parent_max_tokens: int = Field(
        default=1500,
        description="Max tokens per parent chunk",
        validation_alias="PARENT_MAX_TOKENS",
    )
    parent_min_tokens: int = Field(
        default=1200,
        description="Min tokens per parent chunk",
        validation_alias="PARENT_MIN_TOKENS",
    )
    child_max_tokens: int = Field(
        default=250,
        description="Max tokens per child chunk",
        validation_alias="CHILD_MAX_TOKENS",
    )


# Global settings instance
settings = Settings()


# ---------------------------------------------------------------------------
# Convenience properties for backward compatibility
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = settings.embedding_model
EMBEDDING_DIM = settings.embedding_dim
EMBEDDING_MAX_TPM = 25000  # Kept for compat
EMBEDDING_BATCH_SIZE = settings.embedding_batch_size
LLM_MODEL_CHAIN = settings.llm_model_chain
GROQ_MODEL = settings.groq_model if hasattr(settings, "groq_model") else settings.llm_fallback_model