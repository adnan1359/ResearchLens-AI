"""services/providers/openai.py

OpenAI-compatible provider implementation (Groq, vLLM, OpenAI, etc.).
Embeddings via OpenAI API or compatible endpoint.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel

from .base import ChatProvider, EmbeddingProvider, ProviderConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OpenAI-Compatible Embedding Provider
# ---------------------------------------------------------------------------


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible embedding provider (OpenAI, Groq, vLLM, etc.)."""

    # Known model dimensions
    MODEL_DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
        "nomic-embed-text": 768,
        "bge-large-en-v1.5": 1024,
        "bge-base-en-v1.5": 768,
    }

    def __init__(self, config: ProviderConfig):
        self._config = config
        self._model_name = config.model
        self._dimension = self.MODEL_DIMENSIONS.get(config.model, 1536)
        self._client: AsyncOpenAI | None = None

        if config.api_key:
            self._client = AsyncOpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout,
            )
        else:
            logger.warning("API key not set for OpenAI-compatible embeddings — will return zero vectors")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    async def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with exponential backoff retry."""
        if not texts:
            return []

        if not self._client:
            return [[0.0] * self._dimension for _ in texts]

        attempt = 0
        delay = self._config.base_delay

        while attempt <= self._config.max_retries:
            try:
                response = await self._client.embeddings.create(
                    model=self._model_name,
                    input=texts,
                    encoding_format="float",
                )

                embeddings = [d.embedding for d in response.data]
                if embeddings and len(embeddings) == len(texts):
                    if embeddings[0] and len(embeddings[0]) == self._dimension:
                        return embeddings
                    logger.warning(
                        "OpenAI embedding dimension mismatch: expected %d, got %d",
                        self._dimension,
                        len(embeddings[0]) if embeddings[0] else 0,
                    )

            except Exception as exc:
                error_str = str(exc).lower()
                is_retryable = (
                    "429" in error_str
                    or "rate limit" in error_str
                    or "quota" in error_str
                    or "500" in error_str
                    or "502" in error_str
                    or "503" in error_str
                    or "504" in error_str
                )

                if is_retryable and attempt < self._config.max_retries:
                    logger.warning(
                        "OpenAI embedding attempt %d/%d failed (retryable): %s. Retrying in %.1fs...",
                        attempt + 1,
                        self._config.max_retries + 1,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, self._config.max_delay)
                    attempt += 1
                    continue
                else:
                    logger.warning("OpenAI embedding failed after %d attempts: %s", attempt + 1, exc)

            break

        return [[0.0] * self._dimension for _ in texts]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents for ingestion (batched)."""
        # OpenAI API handles batching efficiently (max 2048 inputs)
        batch_size = 100
        results: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = await self._embed_with_retry(batch)
            results.extend(embeddings)

        return results

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query for retrieval."""
        embeddings = await self._embed_with_retry([text])
        return embeddings[0] if embeddings else [0.0] * self._dimension

    async def health_check(self) -> bool:
        """Verify embedding API connectivity."""
        if not self._client:
            return False
        try:
            result = await self.embed_query("health check")
            return len(result) == self._dimension and any(v != 0.0 for v in result)
        except Exception as exc:
            logger.warning("OpenAI embedding health check failed: %s", exc)
            return False


# ---------------------------------------------------------------------------
# OpenAI-Compatible Chat Provider
# ---------------------------------------------------------------------------


class OpenAIChatProvider(ChatProvider):
    """OpenAI-compatible chat provider (Groq, vLLM, OpenAI, etc.)."""

    def __init__(self, config: ProviderConfig, fallback_chain: list[ProviderConfig] | None = None):
        self._config = config
        self._model_name = config.model
        self._fallback_chain = fallback_chain or []
        self._client: AsyncOpenAI | None = None
        self._fallback_clients: list[AsyncOpenAI] = []

        if config.api_key:
            self._client = AsyncOpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout,
            )

        for fb_config in self._fallback_chain:
            if fb_config.api_key:
                self._fallback_clients.append(
                    AsyncOpenAI(
                        api_key=fb_config.api_key,
                        base_url=fb_config.base_url,
                        timeout=fb_config.timeout,
                    )
                )

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_primary_client(self) -> AsyncOpenAI | None:
        return self._client

    def _get_all_clients(self) -> list[tuple[str, AsyncOpenAI]]:
        """Return list of (model_name, client) tuples including fallbacks."""
        clients = []
        if self._client:
            clients.append((self._model_name, self._client))
        for i, fb_config in enumerate(self._fallback_chain):
            if i < len(self._fallback_clients):
                clients.append((fb_config.model, self._fallback_clients[i]))
        return clients

    async def _chat_with_client(
        self,
        client: AsyncOpenAI,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> str:
        """Call a specific OpenAI-compatible client."""
        attempt = 0
        delay = self._config.base_delay

        while attempt <= self._config.max_retries:
            try:
                response_format = {"type": "json_object"} if json_mode else None

                response = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )

                return response.choices[0].message.content or ""

            except Exception as exc:
                error_str = str(exc).lower()
                is_retryable = (
                    "429" in error_str
                    or "rate limit" in error_str
                    or "quota" in error_str
                    or "500" in error_str
                    or "502" in error_str
                    or "503" in error_str
                    or "504" in error_str
                )

                if is_retryable and attempt < self._config.max_retries:
                    logger.warning(
                        "OpenAI-compatible (%s) attempt %d/%d failed (retryable): %s. Retrying in %.1fs...",
                        model,
                        attempt + 1,
                        self._config.max_retries + 1,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, self._config.max_delay)
                    attempt += 1
                    continue
                else:
                    logger.error(
                        "OpenAI-compatible (%s) failed after %d attempts: %s",
                        model,
                        attempt + 1,
                        exc,
                    )
                    raise

        raise RuntimeError(f"OpenAI-compatible ({model}) exhausted all retries")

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
        """Generate a chat completion with fallback chain."""
        clients = self._get_all_clients()

        if not clients:
            raise RuntimeError("No OpenAI-compatible clients configured")

        for model, client in clients:
            try:
                logger.debug("Trying OpenAI-compatible model: %s", model)
                return await self._chat_with_client(
                    client=client,
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=False,
                )
            except Exception as exc:
                logger.warning("OpenAI-compatible model %s failed: %s", model, exc)
                continue

        raise RuntimeError("All OpenAI-compatible models in chain exhausted")

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        temperature: float = 0.0,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> BaseModel:
        """Generate a structured JSON completion with fallback chain."""
        clients = self._get_all_clients()

        if not clients:
            raise RuntimeError("No OpenAI-compatible clients configured")

        for model, client in clients:
            try:
                logger.debug("Trying OpenAI-compatible model (JSON): %s", model)
                raw = await self._chat_with_client(
                    client=client,
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=True,
                )
                data = self._extract_json(raw)
                return schema.model_validate(data)
            except Exception as exc:
                logger.warning("OpenAI-compatible model %s (JSON) failed: %s", model, exc)
                continue

        raise RuntimeError("All OpenAI-compatible models in chain exhausted (JSON mode)")

    async def health_check(self) -> bool:
        """Verify chat API connectivity."""
        if not self._client:
            return False
        try:
            messages = [{"role": "user", "content": "Say 'ok'."}]
            response = await self.chat(messages, temperature=0.0, max_tokens=10)
            return "ok" in response.lower()
        except Exception as exc:
            logger.warning("OpenAI-compatible chat health check failed: %s", exc)
            return False