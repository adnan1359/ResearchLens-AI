# Project Plan: ArXiv RAG Application

## Overview
Build a Retrieval-Augmented Generation (RAG) system that indexes arXiv papers and retrieves relevant content to answer research queries.

---

## Phase 1: Foundation & Setup **(Days 1-2)**

### 1.1 Create Project Structure
```
arxiv_researcher/
├── app/
│   ├── __init__.py
│   ├── main.py          # Entry point
│   ├── config.py        # Configuration management
│   ├── database.py       # ChromaDB connection
│   ├── retriever.py      # RAG pipeline orchestration
│   └── llm_client.py     # LLM integration
├── data/
│   ├── arxiv_metadata.json  # Index metadata
│   └── chunks/             # Chunks storage (optional)
├── notebooks/
│   └── train_embeddings.ipynb
├── tests/
│   ├── test_retrieval.py
│   └── test_rag_pipeline.py
├── .env.example
├── requirements.txt
└── README.md
```

### 1.2 Dependencies Installation
```python
# requirements.txt
arxiv>=1.7.0
langchain-chroma>=1.1.0
chromadb>=1.5.9
langchain-core>=1.7.6
langchain-openai>=0.3.x  # or langchain-ollama for local
python-dotenv>=1.2.4
fastapi>=0.100.0
uvicorn>=0.20.0
pydantic>=2.0
```

---

## Phase 2: Data Collection & Ingestion **(Days 3-5)**

### 2.1 ArXiv API Integration
**Files to create:** `data_collector.py` or `arxiv_source.py`

**Key features:**
- Query arXiv API by keywords, categories, date ranges
- Fetch full paper abstracts and PDFs
- Extract metadata (authors, title, abstract, citations)
- Handle rate limiting and pagination

**Structure:**
```python
class ArxivQueryService:
    """Service for querying arXiv data."""
    
    def search_papers(
        self, 
        query: str,
        max_results: int = 20,
        categories: Optional[List[str]] = None,
        year_range: Optional[Tuple[int, int]] = None
    ) -> List[ArxivPaper]:
        """Search arXiv and return paper metadata."""
    
    def download_paper(self, paper_id: str) -> Dict[str, Any]:
        """Download full paper including PDF and text content."""
```

### 2.2 Document Processing Pipeline
**Files to create:** `document_processor.py`

**Key features:**
- Parse PDFs from arXiv papers
- Extract structured data (authors, affiliations, key equations)
- Chunk documents by semantic segments or sliding windows
- Generate embeddings for chunks

---

## Phase 3: Vector Database Setup **(Days 6-7)**

### 3.1 ChromaDB Integration
**Files to create:** `database.py`

```python
class ArxivVectorStore:
    """ChromaDB instance for storing arXiv paper chunks."""
    
    def __init__(self, db_uri: str = "chroma.db", dimensions: int = 1536):
        # Initialize ChromaDB collection
        self.client = chromadb.Client(db_uri)
        self.collection = self.client.get_collection("arxiv_chunks")
        
    async def add_chunks(
        self, 
        documents: List[str],
        metadatas: List[Dict[str, Any]]
    ) -> int:
        """Batch insert document chunks with metadata."""
    
    async def query_similar(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        filters: Optional[List[Dict]] = None
    ) -> Tuple[List[DocumentChunk], List[Dict]]:
        """Retrieve similar chunks with optional filtering."""
```

---

## Phase 4: RAG Pipeline Construction **(Days 8-10)**

### 4.1 Document Chunking Strategy
**Files to create:** `chunker.py`

Implement multiple chunking strategies:
- **Fixed-size chunks**: Sliding window of 256-512 tokens
- **Semantic chunking**: Chunk around topic changes detected by embeddings
- **Section-based**: Chunk by logical sections (introduction, methods, etc.)

```python
class DocumentChunker:
    """Handle document chunking strategies."""
    
    def split_by_semantic(
        self,
        text: str,
        min_tokens: int = 200,
        max_tokens: int = 500
    ) -> List[Chunk]:
        """Split document using semantic embeddings as separators."""
```

### 4.2 RAG Retrieval Engine
**Files to create:** `retriever.py`

```python
class ArxivRetriever:
    """RAG retrieval pipeline for arXiv papers."""
    
    def __init__(
        self,
        vector_store: ArxivVectorStore,
        query_transformer: Optional[EmbeddingModel] = None
    ):
        self.vector_store = vector_store
        self.embedding_model = query_transformer or ...
    
    async def retrieve_with_rerank(
        self,
        query: str,
        k: int = 5,
        rerank_scores: Optional[Dict[int, float]] = None
    ) -> List[DocumentChunk]:
        """Retrieve relevant chunks with optional reranking."""
```

### 4.3 Hybrid Search Strategy
**Files to create:** `hybrid_search.py`

Combine:
- **Vector search**: Dense retrieval based on embeddings
- **Sparse search**: BM25 keyword matching on abstracts
- **Filter**: Author names, publication year, paper IDs

```python
async def hybrid_retrieve(
    self,
    query_embedding: np.ndarray,
    bm25_queries: List[str],
    filters: Optional[Dict] = None
) -> List[RetrievalResult]:
    """Combine dense and sparse retrieval with filtering."""
```

---

## Phase 5: Response Generation **(Days 11-12)**

### 5.1 RAG Query Pipeline
**Files to create:** `rag_pipeline.py`

```python
class ArxivRAG:
    """Main RAG orchestrator for arXiv research."""
    
    def __init__(self, retriever: ArxivRetriever):
        self.retriever = retriever
    
    async def search_and_retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """Search arXiv and retrieve relevant chunks."""
    
    async def generate_answer(
        self,
        query: str,
        retrieved_chunks: List[RetrievalResult],
        max_tokens: int = 1000,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate answer from context using LLM."""
```

### 5.2 Prompt Templates
**Files to create:** `prompts.py`

```python
PROMPT_CONTEXT_GENERATION = """You are an expert researcher assistant. 
Synthesize the following research passages to provide a coherent summary.

For each passage, include:
1. The key finding or main point
2. Relevant methodology (if mentioned)
3. Key authors/institutions

Passages:
{context}

Generate a synthesized response in 500-800 words."""

PROMPT_ANSWER_GENERATION = """You are an AI research assistant specializing in the provided scientific papers.

Question: {query}

Context from arXiv papers:
{retrieved_context}

Guidelines:
1. Synthesize information from all relevant papers
2. Highlight key findings and conclusions
3. Point to source citations using [Author, Year] format
4. If the question requires specific methodology details, include them
5. Acknowledge uncertainties in the research"""
```

---

## Phase 6: Application Interface **(Days 13-14)**

### 6.1 REST API Server
**Files to create:** `api.py` or `server.py`

```python
from fastapi import FastAPI, Form, HTTPException
from pydantic import BaseModel
from typing import List

app = FastAPI(title="ArXiv RAG Research Assistant")

class SearchRequest(BaseModel):
    query: str
    categories: Optional[List[str]] = None
    year_range: Optional[Tuple[int, int]] = None
    top_k: int = 5
    full_text_search: bool = False

@app.get("/search")
async def search_papers(
    req: SearchRequest,
    query_form: str = Form(...),
    category_form: Optional[str] = Form(None)
):
    """Search arXiv papers."""
```

### 6.2 Chat Interface
**Files to create:** `chat_interface.py` or a Streamlit/Gradio app

```python
def run_chat_app():
    """Interactive chat interface for querying arXiv."""
    
    while True:
        query = input("Enter your research question: ")
        if not query.strip():
            break
        
        answer = await rag_pipeline.generate_answer(query)
        print(f"\nAnswer:\n{answer}")
```

---

## Phase 7: Testing & Validation **(Days 15-16)**

### 7.1 Test Suite Structure
**Files to create:** `tests/test_rag.py`, `tests/test_retriever.py`

Key tests:
- Document retrieval accuracy
- Embedding quality validation
- API endpoint functionality
- System prompt generation

```python
def test_retrieval_accuracy():
    """Test that retriever returns relevant papers."""
    
    query = "transformer architecture neural"
    results = arxiv_client.search_papers(query, max_results=5)
    
    # Check for high relevance in top results
    assert any("transformer" in result["abstract"].lower() 
               for result in results[:3])

def test_rag_pipeline_integration():
    """End-to-end test of RAG pipeline."""
    
    query = "explain large language models"
    rag = ArxivRAG(retriever)
    
    chunks = await rag.search_and_retrieve(query, top_k=3)
    answer = await rag.generate_answer(query, chunks)
    
    assert len(chunks) == 3
    assert len(answer) > 100
```

---

## Phase 8: Optimization & Evaluation **(Days 17-18)**

### 8.1 Evaluation Metrics
**Files to create:** `evaluation.py`

```python
class RAGEvaluator:
    """Evaluate RAG performance on benchmarks."""
    
    def evaluate_precision_recall(
        self, 
        query_dataset: List[Dict],
        retrieval_results: List[RetrievalResult]
    ) -> Dict[str, float]:
        """Calculate precision and recall metrics."""
```

### 8.2 Human Evaluation
- Evaluate generated answers with human experts
- Rate for faithfulness, coherence, completeness
- Collect user feedback on quality

---

## Phase 9: Deployment & Documentation **(Days 19-20)**

### 9.1 Deploy to Production
**Options:**
- Docker container deployment
- Heroku/Render deployment (for web interface)
- Local service for CLI access

### 9.2 Documentation
- API documentation (OpenAPI/Swagger)
- Usage examples
- Architecture diagrams
- Deployment guide

---

## 🎯 Key Dependencies

| Component | Library | Purpose |
|-----------|---------|---------|
| ArXiv scraping | `arxiv` | Fetch papers |
| Vector DB | `chromadb` | Store embeddings |
| LangChain | `langchain-chroma` | RAG pipeline |
| API Server | `fastapi`, `uvicorn` | REST endpoints |
| Chat UI | `gradio` or `streamlit` | Interactive interface |

---

## 📁 Final Project Structure

```
arxiv_researcher/
├── app/
│   ├── __init__.py
│   ├── main.py                      # CLI entry point
│   ├── config.py                    # Config management
│   ├── database.py                  # ChromaDB connection
│   ├── retriever.py                 # RAG pipeline
│   ├── llm_client.py                # LLM integration
│   └── api.py                       # REST API server
├── data/
│   ├── arxiv_metadata.json
│   └── chunks/
├── notebooks/
│   ├── train_embeddings.ipynb
│   └── evaluate_rag.ipynb
├── tests/
│   ├── conftest.py
│   ├── test_data_collector.py
│   ├── test_retriever.py
│   └── test_api.py
├── requirements.txt
├── README.md
└── .env.example
```

---

## 🚀 Quick Start Plan

**Step 1:** Initialize project
```bash
mkdir arxiv_researcher_app && cd arxiv_researcher_app
cp -r /path/to/your/project/* arxiv_researcher_app/
```

**Step 2:** Create basic app structure
```python
# app/main.py
async def main():
    """Main entry point for ArXiv RAG application."""
    
    from app.config import CONFIG
    from app.database import ArxivVectorStore
    
    # Initialize vector store
    db = ArxivVectorStore()
    
    # Run data collection in background
    async with asyncio.create_task(collect_arxiv_data()):
        await serve_app(db)

if __name__ == "__main__":
    asyncio.run(main())
```

**Step 3:** Install dependencies
```bash
uv pip install -r requirements.txt
```

---

This plan provides a solid foundation for building an ArXiv-powered RAG application. The architecture leverages your existing LangChain and ChromaDB infrastructure while adding specialized arXiv integration components. Would you like me to help you implement any specific part of this plan?

**Why this approach:**
- Leverages existing infrastructure (LangChain, ChromaDB)
- Modular design for easy maintenance and iteration
- Multiple deployment options (REST API, CLI, web interface)
- Comprehensive testing from the start
- Evaluation framework built-in