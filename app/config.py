"""
Configuration Management Module

This module provides centralized configuration for the ArXiv RAG application.
Uses python-dotenv to load environment variables.
"""

from functools import lru_cache
from typing import Any, Optional


class Config:
    """Centralized configuration manager for ArXiv RAG."""

    def __init__(self, env_path: str = ".env") -> None:
        self._env_path = env_path

    @property
    def chroma_db_path(self) -> str:
        return self._get_value("CHROMA_DB_PATH", "chroma.db")

    @property
    def max_chroma_size(self) -> int:
        return self._get_value("MAX_CHROMA_SIZE", 50000, int)

    @property
    def api_host(self) -> str:
        return self._get_value("API_HOST", "0.0.0.0")

    @property
    def api_port(self) -> int:
        port = self._get_value("API_PORT", 8000, int)
        # Use random port for development if not specified
        return port if port else None

    @property
    def openai_api_key(self) -> Optional[str]:
        key = self._get_value("OPENAI_API_KEY")
        if key:
            import os
            if not os.getenv("OPENAI_API_KEY"):
                print(
                    "Warning: OPENAI_API_KEY not set, running in demo mode."
                )
        return key

    @property
    def arxiv_timeout(self) -> int:
        return self._get_value("ARXIV_TIMEOUT", 25, int)

    @property
    def parallel_downloads(self) -> int:
        return self._get_value("PARALLEL_DOWNLOADS", 4, int)

    @property
    def top_k_default(self) -> int:
        return self._get_value("TOP_K_DEFAULT", 5, int)

    @property
    def similarity_threshold(self) -> float:
        return self._get_value("SIMILARITY_THRESHOLD", 0.75, float)


def load_config(env_path: str = ".env") -> Config:
    """Load configuration from environment file."""
    config_file = env_path if env_path else ".env"

    import os

    # Load .env file if it exists
    if os.path.exists(config_file):
        with open(config_file, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()

    return Config(env_path=config_file)


@lru_cache(maxsize=1)
def get_config(env_path: str = ".env") -> Config:
    """Get cached configuration instance."""
    return load_config(env_path)
