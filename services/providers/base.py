"""services/providers/base.py

Abstract base classes for embedding and chat providers.
Industry-standard provider abstraction following LangChain/LlamaIndex patterns.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class EmbeddingProvider(ABC):
    """Abstract interface for embedding providers."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        ...

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents (for ingestion)."""
        ...

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query (for retrieval)."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Verify provider connectivity and readiness."""
        ...


class ChatProvider(ABC):
    """Abstract interface for chat/LLM providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the active model identifier."""
        ...

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> str:
        """Generate a chat completion (plain text)."""
        ...

    @abstractmethod
    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        temperature: float = 0.0,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> BaseModel:
        """Generate a structured JSON completion validated against a Pydantic schema."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Verify provider connectivity and readiness."""
        ...


class ProviderConfig(BaseModel):
    """Base configuration for any provider."""

    provider: str  # "gemini" | "ollama" | "openai"
    model: str
    api_key: str | None = None
    base_url: str | None = None
    timeout: float = 60.0
    max_retries: int = 3
    base_delay: float = 2.0
    max_delay: float = 30.0

    class Config:
        extra = "allow"