# ArXiv RAG Research Assistant

A Retrieval-Augmented Generation (RAG) system that indexes arXiv papers and retrieves relevant content to answer research queries.

## Quick Start

```bash
# Install dependencies
uv pip install -r requirements.txt

# Set up environment variables (optional)
cp .env.example .env  # Copy if you need custom settings

# Run CLI mode
python -m app.main --query "transformer architecture neural networks"

# Serve REST API
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

## Project Structure

```
arxiv_researcher/
├── app/
│   ├── __init__.py      # Package initialization
│   ├── main.py          # CLI entry point
│   ├── config.py        # Configuration management
│   ├── database.py       # ChromaDB connection & operations
│   ├── arxiv_source.py  # ArXiv API integration
│   ├── chunker.py       # Document chunking strategies
│   ├── retriever.py      # RAG retrieval pipeline
│   └── api.py           # REST API server (to be added)
├── data/
│   ├── arxiv_metadata.json    # Stored metadata index
│   └── chunks/               # Chunks storage
├── tests/                    # Test suite
├── requirements.txt
└── README.md
```

## Features

- **ArXiv Integration**: Query and download papers from the full arXiv database
- **Vector Search**: ChromaDB-backed similarity search over paper embeddings
- **Multi-strategy Retrieval**: Fixed-size, semantic, and section-based chunking
- **Hybrid Search**: Combines vector similarity with keyword matching
- **RAG Pipeline**: Retrieve relevant context and generate answers via LLM

## Installation

```bash
uv pip install -r requirements.txt
```

Or manually:
```bash
pip install arxiv langchain-chroma chromadb python-dotenv fastapi uvicorn pydantic numpy scikit-learn
```

## Configuration

Set up your environment by editing `.env`:

```bash
# ChromaDB Settings
CHROMA_DB_PATH=./data/chroma.db
MAX_CHROMA_SIZE=50000

# LLM Settings (for answer generation)
OPENAI_API_KEY=your_api_key_here  # Optional, only needed for real answers

# ArXiv Settings
ARXIV_TIMEOUT=25
PARALLEL_DOWNLOADS=4

# RAG Settings
TOP_K_DEFAULT=5
SIMILARITY_THRESHOLD=0.75
```

## Usage Examples

### Search arXiv Papers

```python
from app.arxiv_source import create_arxiv_client, ArxivQueryService

client = create_arxiv_client()
results = await client.search_papers(
    query="transformer architecture neural networks",
    max_results=10,
)

for paper in results[:3]:
    print(f"{paper['arxiv_id']}: {paper['title']}")
```

### Download a Full Paper

```python
from app.arxiv_source import create_arxiv_client

client = create_arxiv_client()
result = await client.download_paper(
    paper_id="arXiv:2305.14318",
)
```

### RAG Retrieval

```python
from app.retriever import create_retriever, RetrievalResult

retriever = create_retriever(top_k=5)
results = await retriever.retrieve_with_rag(
    query="neural networks deep learning architecture",
    k=3,
)

# Access scores and metadata
for result in results:
    print(f"[{result.score:.3f}] {result.metadata.get('arxiv_id', 'N/A')}")
```

### Document Chunking

```python
from app.chunker import DocumentChunker, Chunk

chunker = DocumentChunker()

# Split by tokens (fixed-size with overlap)
chunks = chunker.split_by_tokens(
    text="The transformer architecture uses self-attention mechanisms...",
    min_tokens=200,
    max_tokens=500,
)

for chunk in chunks:
    print(f"[{chunk.chunk_index}] {chunk.text}")
```

## Running the Demo

### CLI Mode

```bash
# Interactive mode
python -m app.main --query "neural networks deep learning"

# Specify number of results
python -m app.main --query "computer vision transformers" --k 5

# Different modes
python -m app.main --query "quantum computing algorithms" --mode api
```

### REST API Mode (if FastAPI is installed)

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Then call `/search` endpoint:
```bash
curl "http://localhost:8000/search?query=neural%20networks&k=5"
```

## Development

### Testing

```bash
uv run pytest tests/ -v
```

### Run App in Background

```bash
uvicorn app.main:main --loop asyncio --reload
```

## Dependencies

- **arxiv**: For querying and downloading papers
- **langchain-chroma**: RAG pipeline orchestration
- **chromadb**: Vector database for embeddings
- **fastapi**: REST API server
- **python-dotenv**: Environment configuration
- **numpy**: Numerical operations
- **scikit-learn**: Semantic chunking support

## License

MIT License - Feel free to use and modify as needed.

## Notes

This is a demonstration project. For production use:
- Add proper error handling for API rate limits
- Implement pagination for large result sets
- Set up monitoring and logging
- Add user authentication if needed
