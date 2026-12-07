"""services/providers/factory.py

Provider factory for creating embedding and chat providers from configuration.
"""

from __future__ import annotations

import logging
from typing import Any

from .base import ChatProvider, EmbeddingProvider, ProviderConfig
from .gemini import GeminiChatProvider, GeminiEmbeddingProvider
from .ollama import OllamaChatProvider, OllamaEmbeddingProvider
from .openai import OpenAIChatProvider, OpenAIEmbeddingProvider
from .nvidia import NvidiaChatProvider, NvidiaEmbeddingProvider

logger = logging.getLogger(__name__)


class ProviderFactory:
    """Factory for creating provider instances from configuration."""

    # Embedding provider registry
    _embedding_providers = {
        "gemini": GeminiEmbeddingProvider,
        "ollama": OllamaEmbeddingProvider,
        "openai": OpenAIEmbeddingProvider,
        "nvidia": NvidiaEmbeddingProvider,
    }

    # Chat provider registry
    _chat_providers = {
        "gemini": GeminiChatProvider,
        "ollama": OllamaChatProvider,
        "openai": OpenAIChatProvider,
        "nvidia": NvidiaChatProvider,
    }

    @classmethod
    def register_embedding_provider(cls, name: str, provider_class: type[EmbeddingProvider]) -> None:
        """Register a custom embedding provider."""
        cls._embedding_providers[name] = provider_class

    @classmethod
    def register_chat_provider(cls, name: str, provider_class: type[ChatProvider]) -> None:
        """Register a custom chat provider."""
        cls._chat_providers[name] = provider_class

    @classmethod
    def create_embedding_provider(cls, config: ProviderConfig) -> EmbeddingProvider:
        """Create an embedding provider from configuration."""
        provider_name = config.provider.lower()

        if provider_name not in cls._embedding_providers:
            available = ", ".join(cls._embedding_providers.keys())
            raise ValueError(f"Unknown embedding provider: {provider_name}. Available: {available}")

        provider_class = cls._embedding_providers[provider_name]
        logger.info("Creating embedding provider: %s (model=%s, dim=%s)", provider_name, config.model, "auto")
        return provider_class(config)

    @classmethod
    def create_chat_provider(
        cls,
        config: ProviderConfig,
        fallback_configs: list[ProviderConfig] | None = None,
    ) -> ChatProvider:
        """Create a chat provider with optional fallback chain."""
        provider_name = config.provider.lower()

        if provider_name not in cls._chat_providers:
            available = ", ".join(cls._chat_providers.keys())
            raise ValueError(f"Unknown chat provider: {provider_name}. Available: {available}")

        provider_class = cls._chat_providers[provider_name]
        logger.info("Creating chat provider: %s (model=%s)", provider_name, config.model)

        if provider_name in ("openai", "nvidia") and fallback_configs:
            return provider_class(config, fallback_configs)
        elif provider_name == "gemini" and fallback_configs:
            # For Gemini, extract model names from fallback configs
            fallback_models = [fb.model for fb in fallback_configs]
            return provider_class(config, fallback_models)
        else:
            return provider_class(config)


def build_provider_configs_from_settings(settings: Any) -> tuple[ProviderConfig, ProviderConfig, list[ProviderConfig]]:
    """
    Build provider configurations from application settings.

    Returns:
        (embedding_config, primary_llm_config, fallback_llm_configs)
    """
    # Embedding config
    embedding_provider = getattr(settings, "embedding_provider", "gemini")
    embedding_config = ProviderConfig(
        provider=embedding_provider,
        model=getattr(settings, "embedding_model", "gemini-embedding-001"),
        api_key=_get_embedding_api_key(settings, embedding_provider),
        base_url=_get_embedding_base_url(settings, embedding_provider),
        timeout=getattr(settings, "embedding_timeout", 60.0),
        max_retries=getattr(settings, "embedding_max_retries", 3),
        base_delay=getattr(settings, "embedding_base_delay", 2.0),
        max_delay=getattr(settings, "embedding_max_delay", 30.0),
    )

    # Primary LLM config
    llm_provider = getattr(settings, "llm_provider", "gemini")
    llm_config = ProviderConfig(
        provider=llm_provider,
        model=getattr(settings, "llm_model", "gemini-3.5-flash"),
        api_key=_get_llm_api_key(settings, llm_provider),
        base_url=_get_llm_base_url(settings, llm_provider),
        timeout=getattr(settings, "llm_timeout", 120.0),
        max_retries=getattr(settings, "llm_max_retries", 3),
        base_delay=getattr(settings, "llm_base_delay", 2.0),
        max_delay=getattr(settings, "llm_max_delay", 30.0),
    )

    # Fallback LLM configs
    fallback_configs: list[ProviderConfig] = []

    # Add Gemini fallbacks if primary is Gemini
    if llm_provider == "gemini":
        for model in getattr(settings, "llm_model_chain", [])[1:]:  # Skip primary
            fallback_configs.append(
                ProviderConfig(
                    provider="gemini",
                    model=model,
                    api_key=getattr(settings, "gemini_api_key", None),
                    timeout=getattr(settings, "llm_timeout", 120.0),
                    max_retries=getattr(settings, "llm_max_retries", 3),
                    base_delay=getattr(settings, "llm_base_delay", 2.0),
                    max_delay=getattr(settings, "llm_max_delay", 30.0),
                )
            )

    # Add configured fallback provider
    fallback_provider = getattr(settings, "llm_fallback_provider", None)
    fallback_model = getattr(settings, "llm_fallback_model", None)
    if fallback_provider and fallback_model:
        fallback_configs.append(
            ProviderConfig(
                provider=fallback_provider,
                model=fallback_model,
                api_key=_get_llm_api_key(settings, fallback_provider),
                base_url=_get_llm_base_url(settings, fallback_provider),
                timeout=getattr(settings, "llm_timeout", 120.0),
                max_retries=getattr(settings, "llm_max_retries", 3),
                base_delay=getattr(settings, "llm_base_delay", 2.0),
                max_delay=getattr(settings, "llm_max_delay", 30.0),
            )
        )

    return embedding_config, llm_config, fallback_configs


def _get_embedding_api_key(settings: Any, provider: str) -> str | None:
    """Get API key for embedding provider."""
    if provider == "gemini":
        return getattr(settings, "gemini_api_key", None)
    elif provider == "ollama":
        return None  # Ollama doesn't need API key
    elif provider == "openai":
        return getattr(settings, "openai_api_key", None)
    elif provider == "nvidia":
        return getattr(settings, "nvidia_api_key", None)
    return None


def _get_embedding_base_url(settings: Any, provider: str) -> str | None:
    """Get base URL for embedding provider."""
    if provider == "ollama":
        return getattr(settings, "ollama_base_url", None)
    elif provider == "openai":
        return getattr(settings, "openai_base_url", None)
    elif provider == "nvidia":
        return getattr(settings, "nvidia_base_url", None)
    return None  # Gemini uses Google's SDK, not base URL


def _get_llm_api_key(settings: Any, provider: str) -> str | None:
    """Get API key for LLM provider."""
    if provider == "gemini":
        return getattr(settings, "gemini_api_key", None)
    elif provider == "ollama":
        return None  # Ollama doesn't need API key
    elif provider == "openai":
        return getattr(settings, "groq_api_key", None)
    elif provider == "nvidia":
        return getattr(settings, "nvidia_api_key", None)
    return None


def _get_llm_base_url(settings: Any, provider: str) -> str | None:
    """Get base URL for LLM provider."""
    if provider == "ollama":
        return getattr(settings, "ollama_llm_base_url", None)
    elif provider == "openai":
        return getattr(settings, "groq_base_url", "https://api.groq.com/openai/v1")
    elif provider == "nvidia":
        return getattr(settings, "nvidia_llm_base_url", None)
    return None  # Gemini uses Google's SDK