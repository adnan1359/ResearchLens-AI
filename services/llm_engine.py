"""services/llm_engine.py

LLM engine powered by pluggable chat provider (Gemini, Ollama, OpenAI-compatible)
for routing and synthesis. Supports model chains and fallback providers.

Embeddings via pluggable provider (Gemini, Ollama, OpenAI-compatible) — see ingestor.py and retriever.py.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from config import settings
from services.providers import build_provider_configs_from_settings, ProviderFactory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chat Provider (pluggable: Gemini, Ollama, OpenAI-compatible)
# ---------------------------------------------------------------------------

_chat_provider = None


def _get_chat_provider():
    """Get or create the chat provider singleton with fallback chain."""
    global _chat_provider
    if _chat_provider is None:
        _, llm_config, fallback_configs = build_provider_configs_from_settings(settings)
        _chat_provider = ProviderFactory.create_chat_provider(llm_config, fallback_configs)
        fallback_models = [fb.model for fb in fallback_configs] if fallback_configs else []
        logger.info(
            "Initialized chat provider: %s (model=%s, fallbacks=%s)",
            llm_config.provider,
            llm_config.model,
            fallback_models,
        )
    return _chat_provider


# ---------------------------------------------------------------------------
# Pydantic output schemas
# ---------------------------------------------------------------------------


class RouteDecision(BaseModel):
    """Routing decision produced by the LLM for an incoming user query."""

    intent: Literal["DISCOVERY", "DEEP_QA", "COMPARE"] = Field(
        description=(
            "DISCOVERY: user wants to find or survey papers on a topic. "
            "DEEP_QA: user asks technical details, equations, hyperparameters, or datasets from papers. "
            "COMPARE: user asks to compare methods, trade-offs, or benchmarks across multiple papers."
        )
    )
    search_queries: list[str] = Field(
        description="1 to 3 focused keyword queries to run against the paper index.",
        min_length=1,
        max_length=3,
    )
    target_paper_titles: list[str] = Field(
        default_factory=list,
        description="Specific paper titles the user explicitly mentioned, if any.",
    )

    @field_validator("search_queries")
    @classmethod
    def at_least_one_query(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("search_queries must contain at least one entry")
        return v[:3]  # hard-cap at 3


class CitationClaim(BaseModel):
    """A single grounded citation linked to an inline [n] marker."""

    claim_id: int = Field(description="Matches the inline [n] marker in answer_markdown.")
    chunk_id: int = Field(description="SQLite child_chunks.chunk_id the claim is sourced from.")
    paper_id: str = Field(description="Unique paper identifier (e.g. arXiv ID).")
    paper_title: str = Field(description="Full paper title.")
    page_number: int = Field(description="Page number within the PDF where the claim appears.")
    bbox: list[float] = Field(
        description="Normalized bounding box [x0, y0, x1, y1] on the page (0.0–1.0)."
    )
    quote_snippet: str = Field(
        description="Short verbatim excerpt (≤ 120 chars) from the source chunk that supports the claim."
    )


class SynthesizedResponse(BaseModel):
    """Full synthesized answer with grounded citations."""

    answer_markdown: str = Field(
        description=(
            "Markdown-formatted answer. Every factual statement or metric must be followed "
            "by an inline citation marker such as [1] or [2] corresponding to claim_id in citations. "
            "When mode is COMPARE, include a Markdown comparison table."
        )
    )
    citations: list[CitationClaim] = Field(
        description="All citation claims referenced in answer_markdown, in claim_id order."
    )
    unanswered_gaps: str | None = Field(
        default=None,
        description=(
            "Explicitly state any aspects of the question that could not be answered "
            "from the provided sources. null if fully answered."
        ),
    )
    timing_ms: dict[str, int] | None = Field(
        default=None,
        description="Per-stage timing in milliseconds: routing, discovery, ingestion, search, synthesis, total."
    )


# ---------------------------------------------------------------------------
# JSON extraction helper (shared across providers)
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> dict:
    """Extract the first JSON object from model output, tolerating markdown fences."""
    # Strip ```json ... ``` or ``` ... ``` fences
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text.strip(), flags=re.MULTILINE)
    # Find the outermost {...} block
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"No JSON object found in model output:\n{text[:500]}")

    json_str = match.group()
    # Fix common JSON issues from LLMs
    # Fix unescaped newlines in strings
    json_str = re.sub(r'(?<!\\)\n', '\\n', json_str)
    # Fix unescaped tabs
    json_str = re.sub(r'(?<!\\)\t', '\\t', json_str)
    # Fix trailing commas
    json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        # Try to fix and retry
        logger.warning("JSON parse failed, attempting repair: %s", e)
        # Remove any control characters
        json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_str)
        return json.loads(json_str)


# ---------------------------------------------------------------------------
# Route query
# ---------------------------------------------------------------------------


def _route_system() -> str:
    return """\
/no_think
You are a research assistant query router. Output ONLY a raw JSON object — no markdown, no explanation.

The JSON must have exactly these three fields:
- "intent": one of "DISCOVERY", "DEEP_QA", or "COMPARE"
- "search_queries": a JSON array of 1 to 3 short keyword phrases for searching papers
- "target_paper_titles": a JSON array of paper titles the user explicitly named (empty array if none)

Intent rules:
- "DISCOVERY"  → user wants to find or survey papers on a topic
- "DEEP_QA"    → user asks technical details, equations, hyperparameters, or datasets from specific papers
- "COMPARE"    → user asks to compare methods, trade-offs, results, or benchmarks across papers

Example output:
{"intent": "COMPARE", "search_queries": ["LoRA memory efficiency", "QLoRA quantization"], "target_paper_titles": []}
"""


async def route_query(query: str, scope: str) -> RouteDecision:
    """Classify the user query and produce focused search queries.

    Parameters
    ----------
    query : str
        The raw user question.
    scope : str
        Contextual scope hint (e.g. ``"public_arxiv"`` or ``"user_local"``).

    Returns
    -------
    RouteDecision
        Structured routing decision with intent and search queries.
    """
    messages = [
        {"role": "system", "content": _route_system()},
        {
            "role": "user",
            "content": f"Scope: {scope}\n\nUser query: {query}",
        },
    ]

    logger.debug("Routing query: %r (scope=%s)", query, scope)
    try:
        provider = _get_chat_provider()
        raw = await provider.chat_json(
            messages=messages,
            schema=RouteDecision,
            temperature=0.0,
            max_tokens=512,
        )
        return raw
    except Exception as exc:
        logger.error("Failed to route query after all fallbacks: %s", exc)
        # Graceful fallback: treat as DISCOVERY with the original query
        return RouteDecision(
            intent="DISCOVERY",
            search_queries=[query[:120]],
            target_paper_titles=[],
        )


# ---------------------------------------------------------------------------
# Synthesize answer
# ---------------------------------------------------------------------------


def _synth_system() -> str:
    return """\
/no_think
You are a precise research synthesizer. Output ONLY a raw JSON object — no markdown fences, no explanation.

The JSON must have exactly these three fields:
- "answer_markdown": a Markdown string answering the question. After every factual statement place [N] where N is a claim_id.
- "citations": a JSON array of citation objects, each with: claim_id (int), chunk_id (int), paper_id (str), paper_title (str), page_number (int), bbox ([x0,y0,x1,y1] floats), quote_snippet (str ≤120 chars verbatim from source)
- "unanswered_gaps": a string describing what could not be answered from the sources, or null if fully answered

Rules:
- Ground every claim strictly in the provided <source> blocks. Never invent facts.
- When mode is COMPARE, include a Markdown comparison table in answer_markdown.
- Each [N] in answer_markdown must correspond to a citation with matching claim_id.

Example output:
{"answer_markdown": "LoRA uses low-rank matrices [1]. QLoRA adds 4-bit quantization [2].", "citations": [{"claim_id": 1, "chunk_id": 42, "paper_id": "2106.09685", "paper_title": "LoRA", "page_number": 3, "bbox": [0.1, 0.2, 0.9, 0.4], "quote_snippet": "low-rank matrices reduce parameters"}, {"claim_id": 2, "chunk_id": 55, "paper_id": "2305.14314", "paper_title": "QLoRA", "page_number": 2, "bbox": [0.0, 0.5, 1.0, 0.7], "quote_snippet": "4-bit NormalFloat quantization"}], "unanswered_gaps": null}
"""


def _format_evidence(evidence: list[dict]) -> str:
    """Render retrieved evidence blocks as numbered XML <source> tags.

    Uses child_content (~250 tokens) instead of parent_content (~1500 tokens)
    and truncates to stay within LLM token budget.
    """
    MAX_CHARS_PER_SOURCE = 800  # ~200 tokens, keeps total well under 8k TPM
    parts: list[str] = []
    for idx, ev in enumerate(evidence, start=1):
        chunk_id = ev.get("chunk_id", "")
        paper_id = ev.get("paper_id", "")
        paper_title = ev.get("paper_title", "")
        section = ev.get("section_title", "")
        page = ev.get("page_number", "")
        # Use child_content (retrieval unit) not parent_content (full section)
        content = ev.get("child_content") or ev.get("parent_content") or ""
        content = content.strip()
        if len(content) > MAX_CHARS_PER_SOURCE:
            content = content[:MAX_CHARS_PER_SOURCE] + "..."
        parts.append(
            f'<source id="{idx}" chunk_id="{chunk_id}" paper_id="{paper_id}" '
            f'paper="{paper_title}" section="{section}" page="{page}">\n'
            f"{content}\n"
            f"</source>"
        )
    return "\n\n".join(parts)


async def synthesize_answer(
    query: str,
    mode: str,
    evidence: list[dict],
) -> SynthesizedResponse:
    """Generate a fully-cited Markdown answer grounded in retrieved evidence.

    Parameters
    ----------
    query : str
        Original user question.
    mode : str
        One of ``"DISCOVERY"``, ``"DEEP_QA"``, or ``"COMPARE"``.
    evidence : list[dict]
        Retrieved chunk dicts from ``hybrid_search``, each containing at minimum:
        ``chunk_id``, ``paper_id``, ``paper_title``, ``section_title``,
        ``child_content``, ``parent_content``, ``page_number``, ``bbox``.

    Returns
    -------
    SynthesizedResponse
        Structured answer with inline citation markers and full citation metadata.
    """
    formatted_sources = _format_evidence(evidence)

    user_content = (
        f"Mode: {mode}\n\n"
        f"Question: {query}\n\n"
        f"Sources:\n{formatted_sources}"
    )

    messages = [
        {"role": "system", "content": _synth_system()},
        {"role": "user", "content": user_content},
    ]

    logger.debug("Synthesizing answer (mode=%s, %d evidence blocks)", mode, len(evidence))
    try:
        provider = _get_chat_provider()
        return await provider.chat_json(
            messages=messages,
            schema=SynthesizedResponse,
            temperature=0.1,
            max_tokens=8192,
        )
    except Exception as exc:
        logger.error("Failed to synthesize answer after all fallbacks: %s", exc)
        # Graceful fallback: return error message without citations
        return SynthesizedResponse(
            answer_markdown=f"Failed to synthesize answer after retries: {exc}",
            citations=[],
            unanswered_gaps="Error during LLM synthesis after all retry attempts.",
        )