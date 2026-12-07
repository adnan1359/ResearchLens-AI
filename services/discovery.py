"""services/discovery.py

Paper discovery: query Semantic Scholar (tier-1) with arXiv fallback,
apply filters, upsert metadata into the local `papers` table.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SS_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SS_FIELDS = "title,abstract,authors,year,venue,citationCount,externalIds,openAccessPdf"
ARXIV_SEARCH_URL = "https://export.arxiv.org/api/query"

VENUE_ALIASES: dict[str, list[str]] = {
    "neurips": ["neurips", "nips", "neural information processing"],
    "iclr": ["iclr", "international conference on learning representations"],
    "icml": ["icml", "international conference on machine learning"],
    "acl": ["acl", "association for computational linguistics"],
    "cvpr": ["cvpr", "computer vision and pattern recognition"],
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_venue(raw: str | None) -> str:
    return (raw or "").strip()


def _venue_matches(raw_venue: str, venue_filter: str) -> bool:
    """Case-insensitive substring match, also checking aliases."""
    if not raw_venue:
        return False
    lower = raw_venue.lower()
    key = venue_filter.lower()
    # Direct substring match
    if key in lower:
        return True
    # Alias expansion
    for canon, aliases in VENUE_ALIASES.items():
        if key == canon or key in aliases:
            return any(a in lower for a in aliases)
    return False


def _extract_arxiv_id(external_ids: dict) -> str | None:
    """Pull arXiv ID from Semantic Scholar's externalIds dict."""
    if not external_ids:
        return None
    return external_ids.get("ArXiv") or external_ids.get("arxiv")


def _ss_to_paper(item: dict) -> dict:
    """Normalize a Semantic Scholar API result to our internal schema."""
    external_ids = item.get("externalIds") or {}
    arxiv_id = _extract_arxiv_id(external_ids)
    paper_id = arxiv_id or item.get("paperId") or ""

    authors_raw = item.get("authors") or []
    authors = ", ".join(a.get("name", "") for a in authors_raw)

    oa_pdf = item.get("openAccessPdf") or {}
    pdf_url = oa_pdf.get("url") or (
        f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None
    )

    return {
        "paper_id": paper_id,
        "title": (item.get("title") or "").strip(),
        "authors": authors,
        "abstract": (item.get("abstract") or "").strip(),
        "year": item.get("year"),
        "venue": _normalize_venue(item.get("venue")),
        "citation_count": item.get("citationCount") or 0,
        "pdf_url": pdf_url,
        "is_parsed": 0,
        "namespace": "public_arxiv",
    }


def _arxiv_entry_to_paper(entry: ET.Element, ns: dict[str, str]) -> dict:
    """Normalize a single arXiv Atom entry to our internal schema."""
    def txt(tag: str) -> str:
        el = entry.find(tag, ns)
        return (el.text or "").strip() if el is not None else ""

    raw_id = txt("atom:id")  # e.g. http://arxiv.org/abs/2301.00001v1
    match = re.search(r"arxiv\.org/abs/([^\s/v]+)", raw_id, re.I)
    arxiv_id = match.group(1) if match else raw_id.split("/")[-1]

    authors = ", ".join(
        (a.find("atom:name", ns).text or "").strip()
        for a in entry.findall("atom:author", ns)
        if a.find("atom:name", ns) is not None
    )

    published = txt("atom:published")  # ISO 8601
    year = int(published[:4]) if published else None

    return {
        "paper_id": arxiv_id,
        "title": txt("atom:title").replace("\n", " "),
        "authors": authors,
        "abstract": txt("atom:summary").replace("\n", " "),
        "year": year,
        "venue": "arXiv",
        "citation_count": 0,
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        "is_parsed": 0,
        "namespace": "public_arxiv",
    }


async def _semantic_scholar_search(
    query: str,
    limit: int,
    client: httpx.AsyncClient,
) -> list[dict]:
    """Call the Semantic Scholar search API with exponential backoff on 429."""
    import os
    headers = {}
    s2_key = os.environ.get("S2_API_KEY") or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if s2_key:
        headers["x-api-key"] = s2_key

    params = {
        "query": query,
        "fields": SS_FIELDS,
        "limit": min(limit * 5, 100),  # over-fetch so we have room to filter
    }
    max_retries = 3
    for attempt in range(max_retries):
        resp = await client.get(SS_SEARCH_URL, params=params, headers=headers, timeout=20)
        if resp.status_code == 429:
            wait = 2 ** attempt
            logger.warning("Semantic Scholar rate-limited; retrying in %ss", wait)
            await asyncio.sleep(wait)
            continue
        resp.raise_for_status()
        data = resp.json()
        return data.get("data") or []
    raise RuntimeError("Semantic Scholar API: rate limited (429)")


async def _arxiv_fallback_search(
    query: str,
    limit: int,
    client: httpx.AsyncClient,
) -> list[dict]:
    """Query the arXiv Atom API as a fallback."""
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": limit * 2,
    }
    resp = await client.get(ARXIV_SEARCH_URL, params=params, timeout=20)
    resp.raise_for_status()
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(resp.text)
    entries = root.findall("atom:entry", ns)
    return [_arxiv_entry_to_paper(e, ns) for e in entries]


def _upsert_papers(papers: list[dict]) -> None:
    """Write discovered paper metadata into the local DB."""
    from db.database import get_connection, insert_paper  # local import to avoid circular deps

    conn = get_connection()
    try:
        for p in papers:
            # Map pdf_url → pdf_path column (we store URL here pre-download)
            record = {**p, "pdf_path": p.get("pdf_url")}
            record.pop("pdf_url", None)
            insert_paper(conn, record)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def search_tier1(
    query: str,
    min_year: int | None = None,
    venue: str | None = None,
    min_citations: int = 0,
    limit: int = 8,
) -> list[dict]:
    """Discover papers via Semantic Scholar, with arXiv fallback.

    Parameters
    ----------
    query : str
        Free-text search query.
    min_year : int | None
        Exclude papers published before this year.
    venue : str | None
        Case-insensitive venue substring filter (e.g. ``"NeurIPS"``, ``"ACL"``).
    min_citations : int
        Minimum citation count (Semantic Scholar only; ignored for arXiv results).
    limit : int
        Maximum number of results to return after filtering.

    Returns
    -------
    list[dict]
        Normalized paper dicts with keys: ``paper_id``, ``title``, ``authors``,
        ``abstract``, ``year``, ``venue``, ``citation_count``, ``pdf_url``,
        ``is_parsed``.
    """
    async with httpx.AsyncClient(
        headers={"User-Agent": "ResearchLensAI/1.0 (research tool)"},
        follow_redirects=True,
    ) as client:
        raw_papers: list[dict] = []
        source = "semantic_scholar"

        # --- Semantic Scholar (primary) ---
        try:
            ss_items = await _semantic_scholar_search(query, limit, client)
            raw_papers = [_ss_to_paper(item) for item in ss_items]
        except Exception as exc:
            logger.warning("Semantic Scholar failed (%s); falling back to arXiv.", exc)
            source = "arxiv"

        # --- arXiv fallback ---
        if source == "arxiv" or not raw_papers:
            try:
                raw_papers = await _arxiv_fallback_search(query, limit, client)
                source = "arxiv"
            except Exception as exc:
                logger.error("arXiv fallback also failed: %s", exc)
                return []

    # --- Filter ---
    filtered: list[dict] = []
    for p in raw_papers:
        if min_year is not None and (p.get("year") or 0) < min_year:
            continue
        if venue and not _venue_matches(p.get("venue") or "", venue):
            continue
        if p.get("citation_count", 0) < min_citations:
            continue
        filtered.append(p)
        if len(filtered) >= limit:
            break

    # --- Upsert to local DB ---
    if filtered:
        try:
            _upsert_papers(filtered)
        except Exception as exc:
            logger.warning("DB upsert failed: %s", exc)

    return filtered
