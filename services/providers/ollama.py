"""services/providers/ollama.py

Ollama provider implementation for local embeddings and chat.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx
from pydantic import BaseModel

from .base import ChatProvider, EmbeddingProvider, ProviderConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ollama Embedding Provider
# ---------------------------------------------------------------------------


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Ollama local embedding provider (e.g., all-minilm:latest, 384-d)."""

    def __init__(self, config: ProviderConfig):
        self._config = config
        self._model_name = config.model
        self._base_url = config.base_url or "http://localhost:11434"
        self._dimension = self._infer_dimension(config.model)
        self._client: httpx.AsyncClient | None = None

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def _infer_dimension(self, model: str) -> int:
        """Infer embedding dimension from model name."""
        model_lower = model.lower()
        if "minilm" in model_lower:
            return 384
        if "nomic" in model_lower or "bge" in model_lower:
            return 768
        if "mxbai" in model_lower:
            return 1024
        # Default for unknown models
        return 384

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._config.timeout),
            )
        return self._client

    async def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with exponential backoff retry."""
        if not texts:
            return []

        client = await self._get_client()
        attempt = 0
        delay = self._config.base_delay

        while attempt <= self._config.max_retries:
            try:
                # Ollama embeddings endpoint
                response = await client.post(
                    "/api/embed",
                    json={
                        "model": self._model_name,
                        "input": texts,
                    },
                )
                response.raise_for_status()
                data = response.json()

                embeddings = data.get("embeddings", [])
                if embeddings and len(embeddings) == len(texts):
                    if embeddings[0] and len(embeddings[0]) == self._dimension:
                        return embeddings
                    logger.warning(
                        "Ollama embedding dimension mismatch: expected %d, got %d",
                        self._dimension,
                        len(embeddings[0]) if embeddings[0] else 0,
                    )

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    logger.error("Ollama model not found: %s", self._model_name)
                    break
                is_retryable = exc.response.status_code >= 500 or exc.response.status_code == 429
            except Exception as exc:
                is_retryable = True
                logger.warning("Ollama embedding request error: %s", exc)

            if is_retryable and attempt < self._config.max_retries:
                logger.warning(
                    "Ollama embedding attempt %d/%d failed. Retrying in %.1fs...",
                    attempt + 1,
                    self._config.max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, self._config.max_delay)
                attempt += 1
                continue
            else:
                logger.warning(
                    "Ollama embedding failed after %d attempts",
                    attempt + 1,
                )
                break

        return [[0.0] * self._dimension for _ in texts]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents for ingestion (batched)."""
        # Ollama handles batching internally
        return await self._embed_with_retry(texts)

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query for retrieval."""
        embeddings = await self._embed_with_retry([text])
        return embeddings[0] if embeddings else [0.0] * self._dimension

    async def health_check(self) -> bool:
        """Verify Ollama connectivity and model availability."""
        try:
            client = await self._get_client()
            # Check if model exists
            response = await client.get("/api/tags")
            response.raise_for_status()
            models = [m["name"] for m in response.json().get("models", [])]
            if self._model_name not in models:
                logger.warning("Ollama model %s not found. Available: %s", self._model_name, models)
                return False

            # Test embedding
            result = await self.embed_query("health check")
            return len(result) == self._dimension and any(v != 0.0 for v in result)
        except Exception as exc:
            logger.warning("Ollama embedding health check failed: %s", exc)
            return False

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None


# ---------------------------------------------------------------------------
# Ollama Chat Provider
# ---------------------------------------------------------------------------


class OllamaChatProvider(ChatProvider):
    """Ollama local chat provider."""

    def __init__(self, config: ProviderConfig):
        self._config = config
        self._model_name = config.model
        self._base_url = config.base_url or "http://localhost:11434"
        self._client: httpx.AsyncClient | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._config.timeout),
            )
        return self._client

    def _messages_to_ollama(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Convert messages to Ollama format (same as OpenAI)."""
        return messages

    async def _chat_with_retry(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> str:
        """Call Ollama chat with retry logic."""
        client = await self._get_client()
        attempt = 0
        delay = self._config.base_delay

        ollama_messages = self._messages_to_ollama(messages)

        while attempt <= self._config.max_retries:
            try:
                payload = {
                    "model": self._model_name,
                    "messages": ollama_messages,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                }

                if json_mode:
                    payload["format"] = "json"

                response = await client.post("/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()

                return data.get("message", {}).get("content", "")

            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    logger.error("Ollama model not found: %s", self._model_name)
                    break
                is_retryable = exc.response.status_code >= 500 or exc.response.status_code == 429
            except Exception as exc:
                is_retryable = True
                logger.warning("Ollama chat request error: %s", exc)

            if is_retryable and attempt < self._config.max_retries:
                logger.warning(
                    "Ollama chat attempt %d/%d failed. Retrying in %.1fs...",
                    attempt + 1,
                    self._config.max_retries + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, self._config.max_delay)
                attempt += 1
                continue
            else:
                logger.warning("Ollama chat failed after %d attempts", attempt + 1)
                break

        raise RuntimeError(f"Ollama ({self._model_name}) exhausted all retries")

    def _extract_json(self, text: str) -> dict:
        """Extract JSON from model output."""
        text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text.strip(), flags=re.MULTILINE)
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"No JSON object found in model output:\n{text[:500]}")

        json_str = match.group()
        json_str = re.sub(r'(?<!\\)\n', '\\n', json_str)
        json_str = re.sub(r'(?<!\\)\t', '\\t', json_str)
        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning("JSON parse failed, attempting repair: %s", e)
            json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)
            return json.loads(json_str)

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> str:
        """Generate a chat completion (plain text)."""
        return await self._chat_with_retry(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        temperature: float = 0.0,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> BaseModel:
        """Generate a structured JSON completion validated against schema."""
        raw = await self._chat_with_retry(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        data = self._extract_json(raw)
        return schema.model_validate(data)

    async def health_check(self) -> bool:
        """Verify Ollama connectivity and model availability."""
        try:
            client = await self._get_client()
            response = await client.get("/api/tags")
            response.raise_for_status()
            models = [m["name"] for m in response.json().get("models", [])]
            if self._model_name not in models:
                logger.warning("Ollama model %s not found. Available: %s", self._model_name, models)
                return False

            messages = [{"role": "user", "content": "Say 'ok'."}]
            response_text = await self.chat(messages, temperature=0.0, max_tokens=10)
            return "ok" in response_text.lower()
        except Exception as exc:
            logger.warning("Ollama chat health check failed: %s", exc)
            return False

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None