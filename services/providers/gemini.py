"""services/providers/gemini.py

Google Gemini provider implementation for embeddings and chat.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import google.generativeai as genai
from google.api_core import exceptions as gcp_exceptions
from pydantic import BaseModel

from .base import ChatProvider, EmbeddingProvider, ProviderConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gemini Embedding Provider
# ---------------------------------------------------------------------------


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini embedding provider (gemini-embedding-001, 3072-d)."""

    def __init__(self, config: ProviderConfig):
        self._config = config
        self._model_name = config.model
        self._dimension = 3072  # Fixed for gemini-embedding-001
        self._configured = False

        if config.api_key:
            genai.configure(api_key=config.api_key)
            self._configured = True
        else:
            logger.warning("GEMINI_API_KEY not set — embeddings will return zero vectors")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_task_type(self, is_query: bool) -> str:
        return "retrieval_query" if is_query else "retrieval_document"

    async def _embed_with_retry(
        self,
        texts: list[str],
        is_query: bool = False,
    ) -> list[list[float]]:
        """Embed texts with exponential backoff retry."""
        if not texts:
            return []

        if not self._configured:
            return [[0.0] * self._dimension for _ in texts]

        attempt = 0
        delay = self._config.base_delay
        task_type = self._get_task_type(is_query)

        while attempt <= self._config.max_retries:
            try:
                response = await asyncio.to_thread(
                    genai.embed_content,
                    model=f"models/{self._model_name}",
                    content=texts,
                    task_type=task_type,
                )

                embeddings = response.get("embedding", [])
                if embeddings and len(embeddings) == len(texts):
                    if embeddings[0] and len(embeddings[0]) == self._dimension:
                        return embeddings
                    logger.warning(
                        "Gemini embedding dimension mismatch: expected %d, got %d",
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
                    or "resource exhausted" in error_str
                )

                if is_retryable and attempt < self._config.max_retries:
                    logger.warning(
                        "Gemini embedding attempt %d/%d failed (retryable): %s. Retrying in %.1fs...",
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
                    logger.warning(
                        "Gemini embedding failed after %d attempts: %s",
                        attempt + 1,
                        exc,
                    )

            break

        return [[0.0] * self._dimension for _ in texts]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents for ingestion (batched)."""
        batch_size = 100  # Gemini API limit
        results: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = await self._embed_with_retry(batch, is_query=False)
            results.extend(embeddings)

        return results

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query for retrieval."""
        embeddings = await self._embed_with_retry([text], is_query=True)
        return embeddings[0] if embeddings else [0.0] * self._dimension

    async def health_check(self) -> bool:
        """Verify Gemini embedding API connectivity."""
        if not self._configured:
            return False
        try:
            result = await self.embed_query("health check")
            return len(result) == self._dimension and any(v != 0.0 for v in result)
        except Exception as exc:
            logger.warning("Gemini embedding health check failed: %s", exc)
            return False


# ---------------------------------------------------------------------------
# Gemini Chat Provider
# ---------------------------------------------------------------------------


class GeminiChatProvider(ChatProvider):
    """Google Gemini chat provider with model chain fallback."""

    def __init__(self, config: ProviderConfig, fallback_chain: list[str] | None = None):
        self._config = config
        self._model_name = config.model
        self._fallback_chain = fallback_chain or []
        self._configured = False

        if config.api_key:
            genai.configure(api_key=config.api_key)
            self._configured = True
        else:
            logger.warning("GEMINI_API_KEY not set — Gemini chat will fail")

    @property
    def model_name(self) -> str:
        return self._model_name

    def _messages_to_gemini(self, messages: list[dict[str, str]]) -> tuple[str | None, list[dict]]:
        """Convert OpenAI-format messages to Gemini format."""
        system_instruction = None
        contents = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                system_instruction = content
            elif role == "user":
                contents.append({"role": "user", "parts": [content]})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [content]})

        return system_instruction, contents

    async def _chat_with_model(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_mime_type: str = "text/plain",
    ) -> str:
        """Call a specific Gemini model with retry logic."""
        if not self._configured:
            raise RuntimeError("Gemini not configured — API key missing")

        system_instruction, contents = self._messages_to_gemini(messages)

        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type=response_mime_type,
        )

        attempt = 0
        delay = self._config.base_delay

        while attempt <= self._config.max_retries:
            try:
                model = genai.GenerativeModel(
                    model_name=f"models/{model_name}",
                    system_instruction=system_instruction,
                    generation_config=generation_config,
                )

                response = await asyncio.to_thread(model.generate_content, contents)
                return response.text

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
                    or "resource exhausted" in error_str
                )

                if is_retryable and attempt < self._config.max_retries:
                    logger.warning(
                        "Gemini (%s) attempt %d/%d failed (retryable): %s. Retrying in %.1fs...",
                        model_name,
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
                        "Gemini (%s) failed after %d attempts: %s",
                        model_name,
                        attempt + 1,
                        exc,
                    )
                    raise

        raise RuntimeError(f"Gemini ({model_name}) exhausted all retries")

    async def _chat_with_fallback(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> str:
        """Try primary model, then fallback chain."""
        response_mime_type = "application/json" if json_mode else "text/plain"

        # Try primary model
        try:
            return await self._chat_with_model(
                self._model_name,
                messages,
                temperature,
                max_tokens,
                response_mime_type,
            )
        except Exception as exc:
            logger.warning("Primary Gemini model %s failed: %s", self._model_name, exc)

        # Try fallback chain
        for fallback_model in self._fallback_chain:
            if fallback_model == self._model_name:
                continue
            try:
                logger.info("Trying fallback Gemini model: %s", fallback_model)
                return await self._chat_with_model(
                    fallback_model,
                    messages,
                    temperature,
                    max_tokens,
                    response_mime_type,
                )
            except Exception as exc:
                logger.warning("Fallback Gemini model %s failed: %s", fallback_model, exc)
                continue

        raise RuntimeError("All Gemini models in chain exhausted")

    def _extract_json(self, text: str) -> dict:
        """Extract JSON from model output, tolerating markdown fences."""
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
        return await self._chat_with_fallback(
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
        raw = await self._chat_with_fallback(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        data = self._extract_json(raw)
        return schema.model_validate(data)

    async def health_check(self) -> bool:
        """Verify Gemini chat API connectivity."""
        if not self._configured:
            return False
        try:
            messages = [{"role": "user", "content": "Say 'ok'."}]
            response = await self.chat(messages, temperature=0.0, max_tokens=10)
            return "ok" in response.lower()
        except Exception as exc:
            logger.warning("Gemini chat health check failed: %s", exc)
            return False