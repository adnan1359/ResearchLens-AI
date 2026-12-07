"""services/retriever.py

Hybrid vector + BM25 retrieval pipeline with Reciprocal Rank Fusion (RRF).
Uses pluggable embedding provider (Gemini, Ollama, OpenAI-compatible) for vector search
and SQLite FTS5 for BM25.
"""

import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional

import sqlite3
import sqlite_vec

from config import settings
from services.providers import build_provider_configs_from_settings, ProviderFactory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding Provider (pluggable: Gemini, Ollama, OpenAI-compatible)
# ---------------------------------------------------------------------------

_query_embedding_provider = None


def _get_query_embedding_provider():
    """Get or create the query embedding provider singleton."""
    global _query_embedding_provider
    if _query_embedding_provider is None:
        embedding_config, _, _ = build_provider_configs_from_settings(settings)
        _query_embedding_provider = ProviderFactory.create_embedding_provider(embedding_config)
        logger.info(
            "Initialized query embedding provider: %s (model=%s, dim=%d)",
            embedding_config.provider,
            embedding_config.model,
            _query_embedding_provider.dimension,
        )
    return _query_embedding_provider


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_connection() -> sqlite3.Connection:
    """Return a connection with the sqlite_vec extension loaded."""
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/research.db"))
    conn = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.enable_load_extension(True)
    conn.load_extension(sqlite_vec.loadable_path())
    conn.enable_load_extension(False)
    return conn


def _vector_search(
    conn: sqlite3.Connection,
    query_embedding: bytes,
    namespace: str,
    paper_ids: Optional[List[str]],
) -> List[Dict[str, Any]]:
    """Top-25 approximate nearest-neighbour search on vec_chunks."""
    sql = """
        SELECT vc.chunk_id, vc.distance
        FROM vec_chunks vc
        JOIN child_chunks cc ON vc.chunk_id = cc.chunk_id
        WHERE vc.embedding MATCH ? AND vc.k = 25 AND cc.namespace = ?
    """
    params: list = [query_embedding, namespace]

    if paper_ids:
        placeholders = ",".join("?" for _ in paper_ids)
        sql += f" AND cc.paper_id IN ({placeholders})"
        params.extend(paper_ids)

    sql += " ORDER BY vc.distance"

    try:
        rows = conn.execute(sql, params).fetchall()
        return [{"chunk_id": r[0], "distance": r[1]} for r in rows]
    except Exception as exc:
        logger.warning("Vector search query error: %s", exc)
        return []


def _sanitize_fts_query(query: str) -> str:
    """Sanitize user query for SQLite FTS5 syntax, quoting hyphenated and special terms."""
    import re
    # Extract alphanumeric words and hyphenated terms
    tokens = re.findall(r"[\w\-]+", query)
    if not tokens:
        return '""'
    # Quote all tokens to prevent syntax errors like 'no such column' on hyphens
    return " ".join(f'"{t}"' for t in tokens)


def _keyword_search(
    conn: sqlite3.Connection,
    query: str,
    namespace: str,
    paper_ids: Optional[List[str]],
) -> List[Dict[str, Any]]:
    """Top-25 BM25 keyword search via the fts_chunks FTS5 table."""
    sanitized_query = _sanitize_fts_query(query)
    sql = """
        SELECT f.chunk_id, bm25(fts_chunks) AS rank
        FROM fts_chunks f
        JOIN child_chunks cc ON f.chunk_id = cc.chunk_id
        WHERE fts_chunks MATCH ?
          AND cc.namespace = ?
    """
    params: list = [sanitized_query, namespace]

    if paper_ids:
        placeholders = ",".join("?" for _ in paper_ids)
        sql += f" AND cc.paper_id IN ({placeholders})"
        params.extend(paper_ids)

    sql += " ORDER BY rank LIMIT 25"

    try:
        rows = conn.execute(sql, params).fetchall()
        return [{"chunk_id": r[0], "bm25": r[1]} for r in rows]
    except Exception as exc:
        logger.debug("FTS5 keyword search error: %s", exc)
        return []


def _rrf_fuse(
    vec_results: List[Dict[str, Any]],
    kw_results: List[Dict[str, Any]],
    k: int = 60,
) -> List[int]:
    """Reciprocal Rank Fusion – returns chunk_ids sorted by fused score."""
    scores: Dict[int, float] = {}

    for rank, item in enumerate(vec_results, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    for rank, item in enumerate(kw_results, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    sorted_ids = sorted(scores, key=scores.get, reverse=True)
    return sorted_ids


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def hybrid_search(
    query: str,
    namespace: str,
    paper_ids: Optional[List[str]] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Run hybrid (vector + BM25) search, fuse with RRF, and return
    the top-k results enriched with metadata and citations.

    Uses pluggable embedding provider (configured via EMBEDDING_PROVIDER)
    for vector search and SQLite FTS5 for BM25.

    Parameters
    ----------
    query : str
        The natural-language search query.
    namespace : str
        ``"public_arxiv"`` or ``"user_local"``.
    paper_ids : list[str] | None
        Optional filter to restrict results to specific papers.
    top_k : int
        Number of final results to return (default 5).

    Returns
    -------
    list[dict]
        Each dict contains ``chunk_id``, ``paper_id``, ``paper_title``,
        ``section_title``, ``child_content``, ``parent_content``,
        ``chunk_type``, ``page_number``, ``bbox`` (parsed JSON list),
        and ``citations`` (up to 5 related entries from ``paper_citations``).
    """
    conn = _get_connection()

    # 1. Encode the query via pluggable embedding provider
    provider = _get_query_embedding_provider()
    query_vec = await provider.embed_query(query)
    query_blob = sqlite_vec.serialize_float32(query_vec)

    # 2. Retrieve candidates from both indexes
    vec_results = _vector_search(conn, query_blob, namespace, paper_ids)
    kw_results = _keyword_search(conn, query, namespace, paper_ids)

    # 3. Reciprocal Rank Fusion
    fused_ids = _rrf_fuse(vec_results, kw_results, k=60)

    if not fused_ids:
        conn.close()
        return []

    final_ids = fused_ids[:top_k]

    # 4. Assemble full result dicts
    results: List[Dict[str, Any]] = []
    for chunk_id in final_ids:
        child = conn.execute(
            """SELECT paper_id, content, chunk_type, page_number, bbox, parent_id
               FROM child_chunks WHERE chunk_id = ?""",
            (chunk_id,),
        ).fetchone()
        if not child:
            continue
        paper_id, child_content, chunk_type, page_number, bbox_str, parent_id = child

        parent = conn.execute(
            "SELECT content, section_title FROM parent_chunks WHERE parent_id = ?",
            (parent_id,),
        ).fetchone()
        parent_content, section_title = parent if parent else ("", "")

        paper_row = conn.execute(
            "SELECT title FROM papers WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()
        paper_title = paper_row[0] if paper_row else ""

        try:
            bbox = json.loads(bbox_str) if bbox_str else []
        except (json.JSONDecodeError, TypeError):
            bbox = []

        citations = conn.execute(
            """SELECT cited_title, cited_arxiv_id, raw_reference
               FROM paper_citations WHERE source_paper_id = ? LIMIT 5""",
            (paper_id,),
        ).fetchall()
        citations = [
            {"cited_title": r[0], "cited_arxiv_id": r[1], "raw_reference": r[2]}
            for r in citations
        ]

        results.append({
            "chunk_id": chunk_id,
            "paper_id": paper_id,
            "paper_title": paper_title,
            "section_title": section_title,
            "child_content": child_content,
            "parent_content": parent_content,
            "chunk_type": chunk_type,
            "page_number": page_number,
            "bbox": bbox,
            "citations": citations,
        })

    conn.close()
    return results