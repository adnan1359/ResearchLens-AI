"""main.py

FastAPI application for ResearchLensAI.
Connects SQLite storage, discovery, PyMuPDF text & table ingestion, hybrid retriever,
and pluggable LLM synthesis (Gemini, Ollama, OpenAI-compatible).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import settings
from db.database import get_connection, init_db
from services.discovery import search_tier1
from services.ingestor import ingest_paper
from services.llm_engine import RouteDecision, SynthesizedResponse, route_query, synthesize_answer
from services.providers import build_provider_configs_from_settings, ProviderFactory
from services.retriever import hybrid_search

# ---------------------------------------------------------------------------
# Logging & Directories
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("researchlens.main")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
PDF_PUBLIC = DATA_DIR / "pdfs" / "public"
PDF_PRIVATE = DATA_DIR / "pdfs" / "private"

for d in (STATIC_DIR, PDF_PUBLIC, PDF_PRIVATE):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Lifespan with Health Checks
# ---------------------------------------------------------------------------


async def _run_health_checks() -> dict[str, bool]:
    """Run health checks on all configured providers."""
    results = {}

    # Build provider configs
    embedding_config, llm_config, fallback_configs = build_provider_configs_from_settings(settings)

    # Check embedding provider
    try:
        emb_provider = ProviderFactory.create_embedding_provider(embedding_config)
        results["embedding"] = await emb_provider.health_check()
        logger.info(
            "Embedding provider health check: %s (provider=%s, model=%s, dim=%d)",
            "OK" if results["embedding"] else "FAILED",
            embedding_config.provider,
            embedding_config.model,
            emb_provider.dimension,
        )
    except Exception as exc:
        results["embedding"] = False
        logger.error("Embedding provider health check failed: %s", exc)

    # Check primary LLM provider
    try:
        chat_provider = ProviderFactory.create_chat_provider(llm_config, fallback_configs)
        results["llm_primary"] = await chat_provider.health_check()
        logger.info(
            "Primary LLM provider health check: %s (provider=%s, model=%s)",
            "OK" if results["llm_primary"] else "FAILED",
            llm_config.provider,
            llm_config.model,
        )
    except Exception as exc:
        results["llm_primary"] = False
        logger.error("Primary LLM provider health check failed: %s", exc)

    # Check fallback LLM providers
    for i, fb_config in enumerate(fallback_configs):
        try:
            fb_provider = ProviderFactory.create_chat_provider(fb_config)
            fb_healthy = await fb_provider.health_check()
            results[f"llm_fallback_{i}"] = fb_healthy
            logger.info(
                "Fallback LLM provider %d health check: %s (provider=%s, model=%s)",
                i,
                "OK" if fb_healthy else "FAILED",
                fb_config.provider,
                fb_config.model,
            )
        except Exception as exc:
            results[f"llm_fallback_{i}"] = False
            logger.error("Fallback LLM provider %d health check failed: %s", i, exc)

    return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing ResearchLensAI database...")
    init_db()

    # Run provider health checks
    logger.info("Running provider health checks...")
    health = await _run_health_checks()

    # Log active configuration
    embedding_config, llm_config, fallback_configs = build_provider_configs_from_settings(settings)
    logger.info(
        "Active configuration: embedding=%s/%s (dim=%d), llm=%s/%s, fallbacks=%s",
        embedding_config.provider,
        embedding_config.model,
        settings.embedding_dim,
        llm_config.provider,
        llm_config.model,
        [f"{fb.provider}/{fb.model}" for fb in fallback_configs],
    )

    # Warn on unhealthy providers
    if not health.get("embedding", False):
        logger.warning("Embedding provider unhealthy — embeddings will be zero vectors")
    if not health.get("llm_primary", False):
        logger.warning("Primary LLM provider unhealthy — will attempt fallbacks")

    # Ensure a basic index.html exists in static/ if not provided
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        index_file.write_text(
            """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ResearchLensAI</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; background: #0f172a; color: #f8fafc; }
        h1 { color: #38bdf8; }
        .card { background: #1e293b; padding: 24px; border-radius: 8px; border: 1px solid #334155; max-width: 600px; }
    </style>
</head>
<body>
    <div class="card">
        <h1>ResearchLensAI</h1>
        <p>Local storage, hybrid vector/BM25 retrieval, and citation-grounded LLM synthesis are active.</p>
        <p>API documentation available at <a href="/docs" style="color:#38bdf8;">/docs</a>.</p>
    </div>
</body>
</html>""",
            encoding="utf-8",
        )
    logger.info("Lifespan startup complete.")
    yield
    logger.info("Lifespan shutdown.")


app = FastAPI(
    title="ResearchLensAI",
    description="Multi-tier literature discovery, PyMuPDF text & table ingestion, hybrid vector + BM25 retrieval, and citation-grounded research synthesizer.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=FileResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


# ---------------------------------------------------------------------------
# API Schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., description="User research question or topic")
    scope: str = Field("public_arxiv", description="'public_arxiv' or 'user_local'")
    min_year: Optional[int] = Field(None, description="Minimum publication year")
    venue: Optional[str] = Field(None, description="Venue substring filter (e.g. NeurIPS, ICLR)")
    min_citations: int = Field(0, description="Minimum citation count threshold")
    selected_paper_ids: Optional[list[str]] = Field(None, description="Specific paper IDs to restrict search to")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/upload")
async def upload_paper(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
):
    """Upload a local PDF file, store in data/pdfs/private/, ingest with PyMuPDF, and index in SQLite."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_stem = Path(file.filename).stem
    safe_stem = "".join(c for c in file_stem if c.isalnum() or c in ("-", "_")).strip() or "paper"
    paper_id = f"local_{safe_stem}_{uuid.uuid4().hex[:6]}"
    saved_path = PDF_PRIVATE / f"{paper_id}.pdf"

    try:
        with open(saved_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as exc:
        logger.error("Failed to save uploaded file: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to save uploaded PDF.")

    effective_title = title.strip() if title and title.strip() else file_stem.replace("_", " ")

    try:
        meta = await ingest_paper(
            paper_id=paper_id,
            pdf_source=str(saved_path),
            namespace="user_local",
            title=effective_title,
        )
        return meta
    except Exception as exc:
        logger.error("Failed to ingest uploaded paper %s: %s", paper_id, exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")


@app.get("/api/papers")
async def list_papers(
    namespace: str = Query("all", description="'public_arxiv', 'user_local', or 'all'")
):
    """Return all papers stored in SQLite."""
    conn = get_connection()
    try:
        if namespace in ("public_arxiv", "user_local"):
            cur = conn.execute(
                """
                SELECT paper_id, title, authors, abstract, year, venue, citation_count,
                       pdf_path, namespace, is_parsed, created_at
                FROM papers
                WHERE namespace = ?
                ORDER BY created_at DESC
                """,
                (namespace,),
            )
        else:
            cur = conn.execute(
                """
                SELECT paper_id, title, authors, abstract, year, venue, citation_count,
                       pdf_path, namespace, is_parsed, created_at
                FROM papers
                ORDER BY created_at DESC
                """
            )
        rows = cur.fetchall()
        papers = []
        for r in rows:
            papers.append({
                "paper_id": r[0],
                "title": r[1],
                "authors": r[2],
                "abstract": r[3],
                "year": r[4],
                "venue": r[5],
                "citation_count": r[6],
                "pdf_path": r[7],
                "namespace": r[8],
                "is_parsed": bool(r[9]),
                "created_at": str(r[10]),
            })
        return papers
    finally:
        conn.close()


@app.get("/api/papers/{paper_id:path}/pdf")
async def get_paper_pdf(paper_id: str):
    """Stream local PDF file for in-browser rendering."""
    conn = get_connection()
    row = None
    try:
        row = conn.execute(
            "SELECT pdf_path FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
    finally:
        conn.close()

    candidate_paths = []
    if row and row[0]:
        candidate_paths.append(Path(row[0]))

    # Fallbacks based on conventions
    sanitized_id = paper_id.replace("/", "_")
    candidate_paths.append(PDF_PUBLIC / f"{sanitized_id}.pdf")
    candidate_paths.append(PDF_PRIVATE / f"{sanitized_id}.pdf")
    candidate_paths.append(PDF_PRIVATE / f"{paper_id}.pdf")

    for p in candidate_paths:
        if p.exists() and p.is_file():
            return FileResponse(
                path=str(p),
                media_type="application/pdf",
                filename=p.name,
            )

    raise HTTPException(status_code=404, detail="PDF file not found locally on disk.")


# ---------------------------------------------------------------------------
# Streaming Research Query
# ---------------------------------------------------------------------------

def _sse_pack(data: dict[str, Any]) -> str:
    """Format dictionary as Server-Sent Events data string."""
    return f"data: {json.dumps(data)}\n\n"


@app.post("/api/query/stream")
async def query_stream(req: QueryRequest):
    """Orchestrate search, ingestion, retrieval, and synthesis via Server-Sent Events."""

    async def event_generator() -> AsyncGenerator[str, None]:
        import time
        timings: dict[str, int] = {}
        total_start = time.perf_counter()

        # 1. Routing
        yield _sse_pack({"type": "status", "message": "Classifying research intent..."})
        route_start = time.perf_counter()
        try:
            decision: RouteDecision = await route_query(req.query, req.scope)
        except Exception as exc:
            logger.warning("Routing fallback due to: %s", exc)
            decision = RouteDecision(
                intent="DISCOVERY",
                search_queries=[req.query],
                target_paper_titles=[],
            )
        timings["routing_ms"] = int((time.perf_counter() - route_start) * 1000)

        discovered_papers: list[dict] = []

        # 2. Scope-based discovery & ingestion
        disc_start = time.perf_counter()
        if req.scope == "public_arxiv":
            yield _sse_pack({"type": "status", "message": "Searching Tier-1 CS/AI literature..."})
            search_term = decision.search_queries[0] if decision.search_queries else req.query
            try:
                discovered_papers = await search_tier1(
                    query=search_term,
                    min_year=req.min_year,
                    venue=req.venue,
                    min_citations=req.min_citations,
                    limit=8,
                )
            except Exception as exc:
                logger.error("Tier-1 discovery error: %s", exc)
                discovered_papers = []

            # Stream discovered papers to UI
            yield _sse_pack({"type": "papers", "data": discovered_papers})

            # Early exit: no papers discovered
            if not discovered_papers:
                timings["discovery_ms"] = int((time.perf_counter() - disc_start) * 1000)
                timings["total_ms"] = int((time.perf_counter() - total_start) * 1000)
                yield _sse_pack({
                    "type": "result",
                    "data": SynthesizedResponse(
                        answer_markdown="No papers found matching your query. Try broadening your search (remove filters, expand year range, or use different keywords).",
                        citations=[],
                        unanswered_gaps="No papers discovered in Semantic Scholar or arXiv for the given query and filters.",
                        timing_ms=timings,
                    ).model_dump()
                })
                return

            # Deep QA or Compare: parse top unparsed papers with PyMuPDF
            if decision.intent in ("DEEP_QA", "COMPARE"):
                to_parse = [
                    p for p in discovered_papers
                    if (not p.get("is_parsed")) and p.get("pdf_url")
                ][:3]
                total_to_parse = len(to_parse)

                for idx, paper in enumerate(to_parse, start=1):
                    yield _sse_pack({
                        "type": "status",
                        "message": f"Parsing paper {idx}/{total_to_parse} with PyMuPDF (extracting tables & text)...",
                    })
                    try:
                        await ingest_paper(
                            paper_id=paper["paper_id"],
                            pdf_source=paper["pdf_url"],
                            namespace="public_arxiv",
                            title=paper.get("title", ""),
                            year=paper.get("year"),
                            venue=paper.get("venue", ""),
                        )
                        paper["is_parsed"] = 1
                    except Exception as exc:
                        logger.error("Ingestion failed for %s: %s", paper.get("paper_id"), exc)

        else:
            # user_local scope: fetch stored papers
            conn = get_connection()
            try:
                cur = conn.execute(
                    """
                    SELECT paper_id, title, authors, abstract, year, venue, citation_count,
                           pdf_path, namespace, is_parsed
                    FROM papers
                    WHERE namespace = 'user_local'
                    ORDER BY created_at DESC
                    """
                )
                local_papers = [
                    {
                        "paper_id": r[0],
                        "title": r[1],
                        "authors": r[2],
                        "abstract": r[3],
                        "year": r[4],
                        "venue": r[5],
                        "citation_count": r[6],
                        "pdf_path": r[7],
                        "namespace": r[8],
                        "is_parsed": bool(r[9]),
                    }
                    for r in cur.fetchall()
                ]
                if req.selected_paper_ids:
                    local_papers = [p for p in local_papers if p["paper_id"] in req.selected_paper_ids]
                yield _sse_pack({"type": "papers", "data": local_papers})

                # Early exit: no local papers
                if not local_papers:
                    timings["discovery_ms"] = int((time.perf_counter() - disc_start) * 1000)
                    timings["total_ms"] = int((time.perf_counter() - total_start) * 1000)
                    yield _sse_pack({
                        "type": "result",
                        "data": SynthesizedResponse(
                            answer_markdown="No papers in your private library. Upload PDFs first, then try again.",
                            citations=[],
                            unanswered_gaps="User local namespace is empty.",
                            timing_ms=timings,
                        ).model_dump()
                    })
                    return
            finally:
                conn.close()

        timings["discovery_ms"] = int((time.perf_counter() - disc_start) * 1000)

        # 3. Hybrid search (vector + BM25 + RRF)
        yield _sse_pack({
            "type": "status",
            "message": "Running hybrid vector + BM25 search with RRF fusion...",
        })

        search_start = time.perf_counter()
        search_ns = "user_local" if req.scope == "user_local" else "public_arxiv"
        paper_filter = req.selected_paper_ids if req.selected_paper_ids else None

        try:
            # hybrid_search is now async (uses pluggable embedding provider)
            evidence = await hybrid_search(
                query=req.query,
                namespace=search_ns,
                paper_ids=paper_filter,
                top_k=5,
            )
        except Exception as exc:
            logger.error("Hybrid search error: %s", exc)
            evidence = []

        timings["search_ms"] = int((time.perf_counter() - search_start) * 1000)

        # Early exit: no evidence found
        if not evidence:
            timings["total_ms"] = int((time.perf_counter() - total_start) * 1000)
            yield _sse_pack({
                "type": "result",
                "data": SynthesizedResponse(
                    answer_markdown="No relevant sources found in the indexed papers for your query. Try rephrasing or selecting different papers.",
                    citations=[],
                    unanswered_gaps="Hybrid search returned zero matching chunks.",
                    timing_ms=timings,
                ).model_dump()
            })
            return

        # 4. Synthesis
        yield _sse_pack({"type": "status", "message": "Synthesizing citation-verified response..."})
        synth_start = time.perf_counter()
        try:
            result: SynthesizedResponse = await synthesize_answer(
                query=req.query,
                mode=decision.intent,
                evidence=evidence,
            )
        except Exception as exc:
            logger.error("Synthesis error: %s", exc)
            result = SynthesizedResponse(
                answer_markdown=f"Failed to synthesize answer: {exc}",
                citations=[],
                unanswered_gaps="Error during LLM synthesis.",
            )
        timings["synthesis_ms"] = int((time.perf_counter() - synth_start) * 1000)

        # Final payload with timing
        timings["total_ms"] = int((time.perf_counter() - total_start) * 1000)
        result.timing_ms = timings
        yield _sse_pack({"type": "result", "data": result.model_dump()})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)