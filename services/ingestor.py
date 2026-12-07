"""services/ingestor.py

High-performance PDF ingestion pipeline powered by pure PyMuPDF (fitz)
with native table extraction (page.find_tables()), bounding box normalization,
and vector embeddings via pluggable provider (Gemini, Ollama, OpenAI-compatible).

Designed for <1 second PDF parsing with zero HuggingFace model downloads.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any

import pymupdf  # Pure C++ PDF engine: sub-second parsing, zero HuggingFace download

from config import settings
from services.providers import build_provider_configs_from_settings, ProviderFactory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding Provider (pluggable: Gemini, Ollama, OpenAI-compatible)
# ---------------------------------------------------------------------------

# Initialize embedding provider from settings
_embedding_provider = None


def _get_embedding_provider():
    """Get or create the embedding provider singleton."""
    global _embedding_provider
    if _embedding_provider is None:
        embedding_config, _, _ = build_provider_configs_from_settings(settings)
        _embedding_provider = ProviderFactory.create_embedding_provider(embedding_config)
        logger.info(
            "Initialized embedding provider: %s (model=%s, dim=%d)",
            embedding_config.provider,
            embedding_config.model,
            _embedding_provider.dimension,
        )
    return _embedding_provider


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PUBLIC = BASE_DIR / "data" / "pdfs" / "public"
PDF_PRIVATE = BASE_DIR / "data" / "pdfs" / "private"

PDF_PUBLIC.mkdir(parents=True, exist_ok=True)
PDF_PRIVATE.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Token-length helpers
# ---------------------------------------------------------------------------

_WS = re.compile(r"\s+")


def _approx_tokens(text: str) -> int:
    """Rough word-based token estimate (1 word ≈ 1.3 tokens)."""
    return int(len(_WS.split(text.strip())) * 1.3)


# ---------------------------------------------------------------------------
# Download helper
# ---------------------------------------------------------------------------

async def _download_pdf(url: str, paper_id: str) -> Path:
    """Download a PDF from *url* into ``data/pdfs/public/`` and return the path."""
    import httpx

    # Polite delay for arXiv
    if "arxiv.org" in url.lower():
        await asyncio.sleep(2)

    dest = PDF_PUBLIC / f"{paper_id.replace('/', '_')}.pdf"
    if dest.exists() and dest.stat().st_size > 1000:
        logger.info("PDF already downloaded: %s", dest)
        return dest

    async with httpx.AsyncClient(
        follow_redirects=True,
        headers={"User-Agent": "ResearchLensAI/1.0"},
        timeout=60,
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        logger.info("Downloaded PDF → %s (%d bytes)", dest, len(resp.content))

    return dest


# ---------------------------------------------------------------------------
# Table & Text formatting helpers
# ---------------------------------------------------------------------------

def _table_to_markdown(extracted_rows: list[list[Any]]) -> str:
    """Convert raw table rows from PyMuPDF find_tables() into valid Markdown."""
    if not extracted_rows:
        return ""
    rows = [[str(cell or "").strip().replace("\n", " ") for cell in row] for row in extracted_rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    num_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (num_cols - len(r)) for r in rows]
    headers = norm_rows[0]
    sep = ["---"] * num_cols
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in norm_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reference extraction
# ---------------------------------------------------------------------------

_ARXIV_ID_RE = re.compile(r"arXiv[:\s]+(\d{4}\.\d{4,5})", re.I)


def _extract_citations(doc_text: str) -> list[dict]:
    """Extract bibliography lines from the document text.

    Looks for a 'References' section and splits it into individual entries.
    """
    ref_match = re.search(
        r"\bReferences\b(.+?)(?:\Z|\n(?:Appendix|Acknowledgments?|About the))",
        doc_text,
        re.S | re.I,
    )
    if not ref_match:
        return []

    ref_block = ref_match.group(1)
    entries = re.split(r"\n\s*(?:\[\d+\]|\(\d+\)|\d+\.)\s+", ref_block)
    citations: list[dict] = []
    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue
        arxiv_match = _ARXIV_ID_RE.search(entry)
        title_match = re.match(r"(.{10,120}?)\.", entry)
        cited_title = title_match.group(1).strip() if title_match else entry[:100]
        citations.append(
            {
                "cited_title": cited_title,
                "cited_arxiv_id": arxiv_match.group(1) if arxiv_match else None,
                "raw_reference": entry[:600],
            }
        )
    return citations


# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------

PARENT_MAX_TOKENS = 1500
PARENT_MIN_TOKENS = 1200
CHILD_MAX_TOKENS = 250


def _build_parent_chunks(
    section_title: str,
    section_items: list[dict],
    paper_id: str,
    namespace: str,
) -> list[dict]:
    """Group items into parent_chunks of ~1200–1500 tokens."""
    parents: list[dict] = []
    buffer_text: list[str] = []
    buffer_tokens = 0
    page_start: int | None = None

    def flush():
        nonlocal buffer_text, buffer_tokens, page_start
        if not buffer_text:
            return
        content = "\n\n".join(buffer_text)
        parents.append(
            {
                "parent_id": str(uuid.uuid4()),
                "paper_id": paper_id,
                "section_title": section_title,
                "content": content,
                "page_start": page_start,
                "namespace": namespace,
            }
        )
        buffer_text = []
        buffer_tokens = 0
        page_start = None

    for item in section_items:
        toks = item["tokens"]
        # Tables always get their own parent so they are never split
        if item.get("chunk_type") == "table":
            flush()
            parents.append(
                {
                    "parent_id": str(uuid.uuid4()),
                    "paper_id": paper_id,
                    "section_title": section_title,
                    "content": item["content"],
                    "page_start": item["page_number"],
                    "namespace": namespace,
                }
            )
            continue
        if page_start is None:
            page_start = item["page_number"]
        if buffer_tokens + toks > PARENT_MAX_TOKENS and buffer_tokens >= PARENT_MIN_TOKENS:
            flush()
        buffer_text.append(item["content"])
        buffer_tokens += toks

    flush()
    return parents


def _split_into_children(
    text: str,
    parent_id: str,
    paper_id: str,
    page_number: int,
    bbox: list[float],
    namespace: str,
    chunk_type: str = "text",
) -> list[dict]:
    """Split text into child chunks of ~250 tokens."""
    words = text.split()
    target = CHILD_MAX_TOKENS
    words_per_chunk = int(target / 1.3)
    children: list[dict] = []
    for i in range(0, max(1, len(words)), words_per_chunk):
        chunk_words = words[i : i + words_per_chunk]
        content = " ".join(chunk_words)
        if not content.strip():
            continue
        children.append(
            {
                "parent_id": parent_id,
                "paper_id": paper_id,
                "content": content,
                "chunk_type": chunk_type,
                "page_number": page_number,
                "bbox": bbox,
                "namespace": namespace,
            }
        )
    return children


# ---------------------------------------------------------------------------
# Main ingest function (Pure PyMuPDF text + find_tables, sub-second)
# ---------------------------------------------------------------------------

async def ingest_paper(
    paper_id: str,
    pdf_source: str,
    namespace: str,
    title: str = "",
    authors: list[str] | None = None,
    year: int | None = None,
    venue: str = "",
) -> dict:
    """Full ingestion pipeline using pure PyMuPDF text + find_tables() extraction.

    Zero Hugging Face model downloads. Parses native text and tables in <1s.
    Embeddings via pluggable provider (configured via EMBEDDING_PROVIDER).
    """
    from db.database import (
        get_connection,
        insert_paper,
        insert_parent_chunk,
        insert_child_chunk,
        insert_vec_chunk,
        insert_fts_chunk,
        insert_citation,
    )

    conn = get_connection()

    # ------------------------------------------------------------------
    # 1. Skip if already parsed
    # ------------------------------------------------------------------
    row = conn.execute(
        "SELECT paper_id, title, authors, abstract, year, venue, citation_count, pdf_path, namespace, is_parsed "
        "FROM papers WHERE paper_id = ? AND is_parsed = 1",
        (paper_id,),
    ).fetchone()
    if row:
        conn.close()
        logger.info("Paper %s already parsed – skipping.", paper_id)
        return {
            "paper_id": row[0], "title": row[1], "authors": row[2],
            "abstract": row[3], "year": row[4], "venue": row[5],
            "citation_count": row[6], "pdf_path": row[7],
            "namespace": row[8], "is_parsed": row[9],
        }

    # ------------------------------------------------------------------
    # 2. Upsert initial paper record
    # ------------------------------------------------------------------
    insert_paper(conn, {
        "paper_id": paper_id,
        "title": title,
        "authors": ", ".join(authors) if authors else "",
        "year": year,
        "venue": venue,
        "namespace": namespace,
        "is_parsed": 0,
    })

    # ------------------------------------------------------------------
    # 3. Resolve PDF path
    # ------------------------------------------------------------------
    is_url = pdf_source.startswith("http://") or pdf_source.startswith("https://")
    if is_url:
        pdf_path = await _download_pdf(pdf_source, paper_id)
    else:
        pdf_path = Path(pdf_source)

    if not pdf_path.exists():
        conn.close()
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Update pdf_path in DB
    conn.execute(
        "UPDATE papers SET pdf_path = ? WHERE paper_id = ?",
        (str(pdf_path), paper_id),
    )
    conn.commit()

    # ------------------------------------------------------------------
    # 4. Pure PyMuPDF text + find_tables() extraction (< 1 second)
    # ------------------------------------------------------------------
    logger.info("Parsing PDF with pure PyMuPDF (fitz + find_tables): %s", pdf_path)
    t_parse_start = time.perf_counter()
    section_map: dict[str, list[dict]] = {}
    current_section = "Introduction"
    full_text_parts: list[str] = []
    table_count = 0

    doc = pymupdf.open(str(pdf_path))
    num_pages = len(doc)
    try:
        for page_idx, page in enumerate(doc, start=1):
            pw = page.rect.width or 1.0
            ph = page.rect.height or 1.0

            # 4a. Fast native table extraction:
            # Check vector drawings first; if present, run find_tables with paths & use_layout=False
            table_bboxes: list[tuple[float, float, float, float]] = []
            dw = page.get_drawings()
            if dw:
                try:
                    tabs = page.find_tables(paths=dw, use_layout=False)
                    for tab in tabs:
                        tb = tab.bbox
                        table_bboxes.append(tb)
                        md_table = _table_to_markdown(tab.extract())
                        if md_table:
                            table_count += 1
                            bbox_norm = [
                                round(tb[0] / pw, 6),
                                round(tb[1] / ph, 6),
                                round(tb[2] / pw, 6),
                                round(tb[3] / ph, 6),
                            ]
                            section_map.setdefault(current_section, []).append({
                                "content": md_table,
                                "chunk_type": "table",
                                "page_number": page_idx,
                                "bbox": bbox_norm,
                                "tokens": _approx_tokens(md_table),
                            })
                except Exception as tab_err:
                    logger.debug("Table detection error on page %d: %s", page_idx, tab_err)

            # 4b. Native text blocks extraction via page.get_text("blocks")
            blocks = page.get_text("blocks")
            for b in blocks:
                # b: (x0, y0, x1, y1, text, block_no, block_type)
                if len(b) >= 5 and b[4].strip() and b[6] == 0:
                    bx0, by0, bx1, by1 = b[:4]
                    # Skip text block if its center is inside a detected table
                    bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
                    if any(tx0 <= bcx <= tx1 and ty0 <= bcy <= ty1 for tx0, ty0, tx1, ty1 in table_bboxes):
                        continue

                    block_text = b[4].strip()
                    full_text_parts.append(block_text)

                    # Check for section header line
                    first_line = block_text.split("\n")[0].strip()
                    if re.match(
                        r"^(\d+\.?\s+[A-Z][A-Za-z\s]{2,40}|Abstract|Introduction|Related Work|Background|Methodology|Method|Experiments|Results|Discussion|Conclusion|References|Appendix)",
                        first_line,
                        re.I,
                    ):
                        current_section = first_line[:60]

                    bbox_norm = [
                        round(bx0 / pw, 6),
                        round(by0 / ph, 6),
                        round(bx1 / pw, 6),
                        round(by1 / ph, 6),
                    ]
                    section_map.setdefault(current_section, []).append({
                        "content": block_text,
                        "chunk_type": "text",
                        "page_number": page_idx,
                        "bbox": bbox_norm,
                        "tokens": _approx_tokens(block_text),
                    })
    finally:
        doc.close()

    t_parse_end = time.perf_counter()
    logger.info(
        "Pure PyMuPDF parsed %d pages (%d tables extracted) in %.3fs",
        num_pages,
        table_count,
        t_parse_end - t_parse_start,
    )

    full_text = "\n\n".join(full_text_parts)

    # ------------------------------------------------------------------
    # 5. Build parents and children, batch embed, and insert
    # ------------------------------------------------------------------
    all_parents: list[dict] = []
    all_children: list[dict] = []

    for section_title, items in section_map.items():
        parents = _build_parent_chunks(section_title, items, paper_id, namespace)
        for parent in parents:
            all_parents.append(parent)
            parent_id = parent["parent_id"]

            if parent["content"]:
                first_item = items[0] if items else {}
                chunk_type = first_item.get("chunk_type", "text")
                page_number = first_item.get("page_number", 1)
                bbox = first_item.get("bbox", [0.0, 0.0, 1.0, 1.0])

                if chunk_type == "table":
                    children = [
                        {
                            "parent_id": parent_id,
                            "paper_id": paper_id,
                            "content": parent["content"],
                            "chunk_type": "table",
                            "page_number": page_number,
                            "bbox": bbox,
                            "namespace": namespace,
                            "section_title": section_title,
                        }
                    ]
                else:
                    raw_children = _split_into_children(
                        parent["content"],
                        parent_id,
                        paper_id,
                        page_number,
                        bbox,
                        namespace,
                    )
                    children = [
                        {**c, "section_title": section_title}
                        for c in raw_children
                    ]
                all_children.extend(children)

    # Batch embed all child chunks via pluggable provider
    if all_children:
        texts = [c["content"] for c in all_children]
        provider = _get_embedding_provider()
        embeddings = await provider.embed_documents(texts)
    else:
        embeddings = []

    # Fast SQLite transaction
    with conn:
        for parent in all_parents:
            insert_parent_chunk(conn, parent)

        for child, emb in zip(all_children, embeddings):
            chunk_id = insert_child_chunk(conn, child)
            insert_vec_chunk(conn, chunk_id, emb)
            insert_fts_chunk(
                conn,
                chunk_id,
                child["content"],
                child.get("section_title", ""),
            )

    # ------------------------------------------------------------------
    # 6. Extract and insert citations
    # ------------------------------------------------------------------
    citations = _extract_citations(full_text)
    with conn:
        for cit in citations:
            insert_citation(conn, {"source_paper_id": paper_id, **cit})
    logger.info("Inserted %d citations for %s", len(citations), paper_id)

    # ------------------------------------------------------------------
    # 7. Mark is_parsed = 1
    # ------------------------------------------------------------------
    conn.execute(
        "UPDATE papers SET is_parsed = 1, title = COALESCE(NULLIF(title,''), ?) WHERE paper_id = ?",
        (title, paper_id),
    )
    conn.commit()

    # Return final metadata
    final = conn.execute(
        "SELECT paper_id, title, authors, abstract, year, venue, citation_count, pdf_path, namespace, is_parsed "
        "FROM papers WHERE paper_id = ?",
        (paper_id,),
    ).fetchone()
    conn.close()

    return {
        "paper_id": final[0], "title": final[1], "authors": final[2],
        "abstract": final[3], "year": final[4], "venue": final[5],
        "citation_count": final[6], "pdf_path": final[7],
        "namespace": final[8], "is_parsed": final[9],
    }