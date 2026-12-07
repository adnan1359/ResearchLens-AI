"""services/providers/__init__

Provider abstraction layer for embeddings and chat.
Industry-standard interface supporting Gemini, Ollama, OpenAI-compatible providers.
"""

from __future__ import annotations

from .base import ChatProvider, EmbeddingProvider, ProviderConfig
from .factory import ProviderFactory, build_provider_configs_from_settings
from .gemini import GeminiChatProvider, GeminiEmbeddingProvider
from .ollama import OllamaChatProvider, OllamaEmbeddingProvider
from .openai import OpenAIChatProvider, OpenAIEmbeddingProvider

__all__ = [
    # Base interfaces
    "EmbeddingProvider",
    "ChatProvider",
    "ProviderConfig",
    # Factory
    "ProviderFactory",
    "build_provider_configs_from_settings",
    # Implementations
    "GeminiEmbeddingProvider",
    "GeminiChatProvider",
    "OllamaEmbeddingProvider",
    "OllamaChatProvider",
    "OpenAIEmbeddingProvider",
    "OpenAIChatProvider",
]