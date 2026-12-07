# ResearchLensAI

> **Local AI Research Workbench** — Discover, ingest, retrieve, and synthesize research papers with citation-grounded answers and click-to-verify PDF highlighting.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Ollama](https://img.shields.io/badge/Ollama-Embeddings-black.svg)](https://ollama.com)
[![Groq](https://img.shields.io/badge/Groq-LLM%20%28llama--3.1--8b--instant%29-FF6B35.svg)](https://groq.com)
[![SQLite](https://img.shields.io/badge/SQLite-vec%20%2B%20FTS5-003B57.svg)](https://sqlite.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## ✨ Features

| Capability | Description |
|------------|-------------|
| **🔍 Literature Discovery** | Search Semantic Scholar (Tier-1 CS/AI) with arXiv fallback; filter by venue, year, citations |
| **📄 PDF Ingestion** | PyMuPDF native text + `find_tables()` extraction; preserves Markdown tables as atomic chunks |
| **🧠 Hybrid Retrieval** | Vector (sqlite-vec) + BM25 (FTS5) with Reciprocal Rank Fusion; cross-encoder reranking ready |
| **🤖 Grounded Synthesis** | Groq `llama-3.1-8b-instant` produces cited Markdown with inline `[N]` markers linked to source chunks |
| **🎯 Click-to-Verify** | Click any citation `[N]` → PDF loads, jumps to page, highlights exact bounding box |
| **🔒 Private Library** | Upload PDFs → auto-parse & index → query restricted to your papers |
| **⚡ Streaming UX** | SSE progress: routing → discovery → parsing → retrieval → synthesis |
| **🏠 Hybrid Local/Cloud** | Embeddings local (Ollama), LLM via Groq API; no Docker, PostgreSQL, Qdrant, Neo4j, or Hugging Face downloads |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      ResearchLensAI                              │
├─────────────────────────────────────────────────────────────────┤
│  FastAPI + SSE                                                    │
│  ├── /api/upload          → Ingestor (PyMuPDF)                  │
│  ├── /api/papers          → Discovery (S2 + arXiv)              │
│  ├── /api/query/stream    → Retriever (vec + BM25 + RRF)        │
│  └── /api/papers/{id}/pdf → PDF.js viewer                       │
├─────────────────────────────────────────────────────────────────┤
│  SQLite (data/research.db)                                       │
│  ├── papers              → Metadata + parsing status            │
│  ├── parent_chunks       → Section-level (~1.5k tokens)         │
│  ├── child_chunks        → Retrieval units (~250 tokens)        │
│  ├── vec_chunks          → float[384] embeddings (sqlite-vec)   │
│  ├── fts_chunks          → Full-text search (FTS5)              │
│  └── paper_citations     → Extracted bibliography               │
├─────────────────────────────────────────────────────────────────┤
│  Ollama (localhost:11434)           │  Groq API                 │
│  └── all-minilm:latest   → 384-d    │  └── llama-3.1-8b-instant │
│       embeddings (CPU, fast)        │       → JSON synthesis    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.11+**
- **Ollama** installed and running (for embeddings)
- **Groq API key** (for LLM synthesis)

```bash
# 1. Start Ollama (for embeddings)
ollama serve

# 2. Pull embedding model (one-time)
ollama pull all-minilm:latest    # 384-d embeddings (~22 MB)

# 3. Set Groq API key (required for LLM)
export GROQ_API_KEY="your_groq_api_key_here"

# 4. Clone & install
git clone <your-repo>
cd ResearchLensAI
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 5. Run
python main.py
# → http://localhost:8000
```

### Optional: Semantic Scholar API Key
For higher rate limits, set an API key:
```bash
export S2_API_KEY="your_key_here"
# or
export SEMANTIC_SCHOLAR_API_KEY="your_key_here"
```

---

## 📖 Usage Guide

### 1. Global Literature Search (arXiv + Semantic Scholar)
- **Scope**: "Global CS/AI (arXiv)" toggle (default)
- **Filters**: Venue (NeurIPS, ICLR, ICML, ACL, CVPR), Min Year, Min Citations
- **Query**: "Compare LoRA and QLoRA memory efficiency"
- **Flow**: Discovery → (auto-parse top papers for DEEP_QA/COMPARE) → Hybrid Search → Synthesis

### 2. Private Library
- **Scope**: "My Private Library" toggle
- **Upload**: Click "Upload PDF" → PyMuPDF parses tables + text → indexed locally
- **Select**: Check papers to restrict query scope
- **Query**: "What dataset does my paper use?"

### 3. Citation Verification
- Every claim in the answer has a clickable badge `[1]`, `[2]`, ...
- Click badge → Right pane loads PDF, jumps to page, highlights exact sentence/table
- Bottom footer shows verbatim quote snippet

### 4. Query Modes (Auto-Routed)
| Mode | Trigger | Behavior |
|------|---------|----------|
| **DISCOVERY** | "Find papers on X", "Survey of Y" | Search + return paper list |
| **DEEP_QA** | "What hyperparameters in paper Z?" | Parse top papers → retrieve → detailed answer |
| **COMPARE** | "Compare A vs B" | Parse multiple → comparison table in answer |

---

## 📁 Project Structure

```
ResearchLensAI/
├── SPEC.md                    # Technical specification (this repo)
├── README.md                  # This file
├── .antigravity/rules.md      # Immutable project constraints
├── pyproject.toml             # Package config
├── requirements.txt           # Pip dependencies
├── main.py                    # FastAPI app + endpoints
├── db/
│   └── database.py            # SQLite schema + CRUD + vec/fts init
├── services/
│   ├── ingestor.py            # PyMuPDF parsing + chunking + embedding
│   ├── discovery.py           # Semantic Scholar + arXiv discovery
│   ├── retriever.py           # Hybrid vector + BM25 + RRF
│   └── llm_engine.py          # Routing + grounded synthesis
└── static/
    └── index.html             # SPA: chat + PDF viewer + citation verify
```

---

## 🔧 Configuration

### Environment Variables
| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | **Yes** | — | Groq API key for LLM (llama-3.1-8b-instant) |
| `S2_API_KEY` | No | — | Semantic Scholar API key |
| `SEMANTIC_SCHOLAR_API_KEY` | No | — | Alias for above |

### Model Parameters (in `services/llm_engine.py`)
```python
GROQ_MODEL = "llama-3.1-8b-instant"
CTX_WINDOW = 131072
# Routing: temperature=0.0, max_tokens=512
# Synthesis: temperature=0.1, max_tokens=8192
```

### Chunking Parameters (in `services/ingestor.py`)
```python
PARENT_MAX_TOKENS = 1500
PARENT_MIN_TOKENS = 1200
CHILD_MAX_TOKENS = 250
```

---

## 🧪 API Reference

### Upload PDF
```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@paper.pdf" \
  -F "title=My Paper Title"
```

### List Papers
```bash
curl "http://localhost:8000/api/papers?namespace=user_local"
# namespace: public_arxiv | user_local | all
```

### Stream Research Query
```bash
curl -X POST http://localhost:8000/api/query/stream \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does speculative decoding work?",
    "scope": "public_arxiv",
    "min_year": 2022,
    "venue": "ICML",
    "min_citations": 5
  }'
```

**SSE Events**:
```json
{"type": "status", "message": "Classifying research intent..."}
{"type": "papers", "data": [...]}
{"type": "status", "message": "Running hybrid vector + BM25 search..."}
{"type": "result", "data": {"answer_markdown": "...", "citations": [...], "unanswered_gaps": null}}
```

### Stream PDF
```
GET /api/papers/{paper_id}/pdf
```

---

## 🎨 Frontend Features

| Component | Tech |
|-----------|------|
| Styling | Tailwind CSS (CDN, dark mode) |
| Markdown | Marked.js |
| PDF Rendering | PDF.js v4 (ES Module, Web Worker) |
| Highlighting | Dual-canvas overlay (PDF + bounding box) |
| State | Vanilla JS (no framework) |

---

## 📊 Performance

| Operation | Typical Time |
|-----------|-------------|
| PDF parse (50 pages, text + tables) | < 1 s |
| Embed 64 chunks (all-minilm) | 200–500 ms |
| Vector search (top-25) | 10–50 ms |
| BM25 search (top-25) | 5–20 ms |
| RRF fusion + enrich | 5–15 ms |
| LLM routing (Groq llama-3.1-8b-instant) | 200–500 ms |
| LLM synthesis (Groq llama-3.1-8b-instant) | 1–3 s |

---

## 🛠 Development

### Run with Auto-Reload
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Database Debug
```bash
sqlite3 data/research.db
.tables
.schema papers
SELECT paper_id, title, is_parsed FROM papers LIMIT 5;
```

### Logs
```bash
# Structured logging to stdout
python main.py 2>&1 | jq .
```

---

## 🔮 Roadmap (v2.0)

- [ ] Cross-encoder reranking (local `bge-reranker-base`)
- [ ] Multi-hop reasoning for complex comparisons
- [ ] Citation graph visualization
- [ ] Export to Markdown/PDF/Notion
- [ ] Web search tier for latest preprints
- [ ] Evaluation harness (retrieval + synthesis metrics)
- [ ] User accounts + shared libraries

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **PyMuPDF** — Insanely fast PDF parsing
- **sqlite-vec** — Vector search in SQLite
- **Ollama** — Local embeddings runtime (all-minilm:latest)
- **Groq** — Ultra-fast LLM inference (llama-3.1-8b-instant)
- **Semantic Scholar** — Paper metadata API
- **arXiv** — Open access repository
- **PDF.js** — Browser PDF rendering
- **Tailwind CSS** — Utility-first styling

---

**Built for researchers who want local embeddings, fast cloud LLM, and citation-grounded AI assistance.**