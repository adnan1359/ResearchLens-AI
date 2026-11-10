# CLAUDE.md - ArXiv RAG Research Assistant Project

## 📌 What This Project Is

**Project Name:** ArXiv RAG Research Assistant  
**Purpose:** Build a Retrieval-Augmented Generation (RAG) system that indexes arXiv papers and answers research queries using relevant paper content.  
**Current Status:** Phase 1 complete - foundation infrastructure built with demo mode working. Ready for Phase 2 implementation.

## 🛠 Tech Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| ArXiv API | `arxiv>=1.7.0` | Query papers, download PDFs |
| Vector DB | `chromadb>=1.5.9` | Store embeddings for similarity search |
| RAG Framework | `langchain-chroma`, `langchain-core` | Pipeline orchestration |
| API Server | `fastapi>=0.100.0`, `uvicorn` | REST endpoints |
| Utilities | `python-dotenv`, `numpy`, `pydantic` | Config, numerics, validation |

## 📁 Folder Structure

```
arxiv_researcher/
├── app/                          # Core application modules (~1200 lines)
│   ├── __init__.py               # Package init
│   ├── main.py                   # CLI entry point (demo mode working) ✅
│   ├── config.py                 # Configuration management
│   ├── database.py               # ChromaDB vector store interface
│   ├── arxiv_source.py           # ArXiv API integration layer
│   ├── chunker.py                # Document chunking strategies
│   ├── retriever.py              # RAG retrieval pipeline
│   └── utils.py                  # Utility functions for demo
├── tests/                        # Test suite (conftest, test_chunker)
├── data/                         # Chunks storage (empty - create later)
├── notebooks/                    # ML experimentation notebooks
├── requirements.txt              # Dependencies list ✓
├── .env.example                   # Environment variables template ✓
└── README.md                      # Project documentation ✓

Total: 7 Python modules, ~1400 lines + docs
```

## 🏗 Key Architectural Decisions

### 1. Demo-Friendly Fallback Pattern
- **Decision:** Build with mock/demo mode that works without ChromaDB/arXiv library installation
- **Benefit:** Users can run and demonstrate immediately, only install libs for full functionality
- **Implementation:** `retriever.py` has `is_demo_mode()` check; falls back to mock generation

### 2. Modular Async Design
- **Decision:** Separate async functions (search, retrieve, collect) from CLI orchestration
- **Benefit:** Easy to replace individual components without rewriting entire app
- **Example:** Swap retriever for different backend with `create_retriever()` factory pattern

### 3. ChromaDB Integration First Class
- **Decision:** ArxivVectorStore class in `database.py` handles all vector operations
- **Benefit:** Centralized database logic, easy to swap implementations later
- **Pattern:** Query methods return standardized result dict with `['results', 'distances']`

### 4. Configuration Layering
- **Decision:** `.env.example` defines defaults; config.py loads variables safely
- **Benefit:** Users can customize without touching core code
- **Safety:** Graceful degradation if .env missing

## 🎯 Development Workflow

1. **Install dependencies**: `uv pip install -r requirements.txt`
2. **Run demo CLI**: `python -m app.main --query "transformer" --k 3`
3. **Configure** (optional): `cp .env.example .env`, edit variables
4. **Collect data**: Implement Phase 2 to connect real ArXiv API

## 🔧 Build & Run Commands

### Install
```bash
uv pip install -r requirements.txt
```

### CLI Demo Mode (Already Working)
```bash
python -m app.main --query "neural networks deep learning"
# or: python -m app.main --k 5 --mode collect
```

### Full API Server (after Phase 5+)
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

### Test Suite
```bash
uv run pytest tests/ -v
```

## ⚠️ Important Gotchas

1. **Import Chain Order**: When importing modules, expect `config.py` to need `app/utils.py` before it's fully available
   - Solution: Use imports inside async functions or safe try/except blocks

2. **Virtual Environment Setup**: Must set `.venv/lib/python3.14` in PATH or use `uv run` command

3. **Demo vs Production**: Demo mode generates mock data; full mode requires real ChromaDB setup + arXiv API integration (Phase 2+)

4. **Async Context**: All async functions must be called via `asyncio.run()` from main entry point

5. **Memory Limits**: Document chunking defaults to 128-256 tokens; increase if using larger models

## 📊 Current Progress

| Phase | Status | Notes |
|-------|--------|-------|
| 1 | ✅ COMPLETE | All files created, demo CLI works |
| 2 | ⏸️ PENDING | ArXiv API integration (install arxiv lib) |
| 3 | ⏸️ PENDING | ChromaDB integration + operations |
| 4 | ⏸️ PENDING | RAG retrieval optimization |
| 5 | ⏸️ PENDING | LLM integration for answer generation |
| 6 | ⏸️ PENDING | REST API server & web interface |

**Total estimated timeline:** ~13 days if implemented in order

## 📚 Files Reference

- `PROJECT_STATUS.md` - Project roadmap and status tracker
- `README.md` - Full project documentation
- `requirements.txt` - Installation dependencies
- `.env.example` - Environment configuration template

## 🔙 Previous Sessions

None (fresh start)

---

*Created by Claude Code | Last updated: Phase 1 completion*
