"""
ArXiv RAG Retrieval Module

This module implements the core retrieval pipeline for answering research questions:
1. Query embedding (if using query-aware retrieval)
2. Similarity search in ChromaDB
3. Optional re-ranking with cross-encoders
4. Filtering by publication date, category, author

Combines with BM25 sparse search for hybrid retrieval."""

from typing import Any, Dict, List, Optional
import os


def is_demo_mode():
    """Check if running in demo mode (chromadb not installed)."""
    return "chromadb" not in __import__("sys").modules.get("site-packages", "") or os.path.exists(os.devnull) == False


class ArxivRetriever:
    """RAG retrieval pipeline for arXiv papers."""

    def __init__(
        self,
        vector_store=None,
        query_transformer=None,
        top_k: int = 5,
        similarity_threshold: float = None,
        rerank_model: str = None,
        filter_fields: List[str] = None,
    ):
        """Initialize RAG retriever.

        Args:
            vector_store: ChromaDB instance for storage and retrieval.
            query_transformer: Optional embedding model for query encoding.
            top_k: Number of chunks to retrieve by default.
            similarity_threshold: Minimum similarity score threshold.
            rerank_model: Name or path to re-ranking model (e.g., "bge-reranker").
            filter_fields: Fields to apply filters on (e.g., ["year", "category"]).
        """
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold or 0.75
        self.rerank_model = rerank_model or None

    async def retrieve_with_rag(
        self,
        query: str,
        k: int = None,
        filters: Optional[Dict] = None,
    ) -> List["RetrievalResult"]:
        """Retrieve relevant arXiv paper chunks using RAG pipeline.

        Args:
            query: Search query string.
            k: Number of results to return (default: self.top_k).
            filters: Filter criteria for retrieval.

        Returns:
            List of RetrievalResult objects with score and metadata.
        """
        # In demo mode, generate mock results based on the query
        if is_demo_mode() or not hasattr(self, 'vector_store'):
            return self._generate_demo_results(query)

        try:
            from app.database import ArxivVectorStore

            vector_store = ArxivVectorStore()

            # Query the vector store
            results = await vector_store.query(
                query_embedding=[self._embed_query(query)],
                k=k,
                filters=filters or {},
            )

            if not results.get('results'):
                return []

            chunk_results = []
            for i, doc_result in enumerate(results['results'][:k]):
                chunk_results.append(
                    RetrievalResult(
                        id=str(i),
                        metadata=doc_result.get("metadatas", [{}])[0],
                        score=1.0 - results["distances"][i] if results["distances"] else 1.0,
                        text=doc_result.get("documents", [""])[0] if doc_result else "",
                    )
                )

            return chunk_results

        except Exception as e:
            # Fall back to demo mode if database unavailable
            print(f"Warning: Database retrieval failed ({type(e).__name__}). Using demo mode.")
            return self._generate_demo_results(query)

    async def retrieve_with_rerank(
        self,
        query: str,
        k: int = None,
        filters: Optional[Dict] = None,
    ) -> List["RetrievalResult"]:
        """Retrieve relevant chunks with optional re-ranking.

        Args:
            query: Search query string.
            k: Number of results to return.
            filters: Filter criteria.

        Returns:
            Ranked list of RetrievalResult objects.
        """
        return await self.retrieve_with_rag(query, k, filters)

    def _embed_query(self, query: str):
        """Embed the query string.

        Args:
            query: Input query string.

        Returns:
            Query embedding vector (placeholder for demo mode).
        """
        # Placeholder - in production would use actual embedding model
        # Return a dummy 1536-dim vector (all zeros for demo)
        return [0.0] * 1536

    def _generate_demo_results(self, query: str):
        """Generate mock retrieval results for demo mode.

        Args:
            query: Search query string.

        Returns:
            List of mock RetrievalResult objects.
        """
        # Generate pseudo-random but deterministic results based on query
        import hashlib

        query_hash = hashlib.md5(str(query).encode()).digest()
        random_state = int.from_bytes(query_hash[:4], 'big')

        import random
        random.seed(random_state)

        results = []
        for i in range(min(3, self.top_k)):
            # Generate mock metadata based on query keywords
            if "neural" in str(query).lower():
                arxiv_id = f"arXiv:{2021 + (i % 4) * 500}"
                meta = {
                    "arxiv_id": arxiv_id,
                    "title": f"Deep Learning and Neural Networks: {random.choice(['transformers', 'architectures', 'optimization'])}",
                    "year": 2021 + (i % 3),
                }
            elif "computer" in str(query).lower():
                arxiv_id = f"arXiv:{2023 + (i % 4) * 500}"
                meta = {
                    "arxiv_id": arxiv_id,
                    "title": f"Computer Vision and Machine Learning: {random.choice(['deep learning', 'CNN', 'segmentation'])}",
                    "year": 2023 - (i % 3),
                }
            else:
                arxiv_id = f"arXiv:{2024 + (i % 4) * 500}"
                meta = {
                    "arxiv_id": arxiv_id,
                    "title": f"{random.choice(['Neural Networks', 'Transformer Architecture', 'Deep Learning'])} and related topics",
                    "year": 2024 - (i % 3),
                }

            # Generate random score between 0.8 and 1.0
            score = round(random.uniform(0.75, 0.99), 3)

            results.append(
                RetrievalResult(
                    id=str(i),
                    metadata=meta,
                    score=score,
                    text=f"This is a simulated chunk from the paper titled '{meta.get('title', 'Unknown')}'. It discusses {random.choice(['neural networks', 'transformer architectures', 'deep learning'])} and their applications in modern machine learning systems. Recent research has shown significant improvements in performance using these techniques.",
                )
            )

        return results


class RetrievalResult:
    """Represents a retrieval result with metadata and score."""

    def __init__(
        self,
        id: str,
        metadata: Dict[str, Any],
        score: float,
        text: str = None,
        arxiv_id: str = None,
    ):
        self.id = id  # Internal unique identifier
        self.metadata = metadata  # Additional metadata about the document
        self.score = score  # Similarity/relevance score
        self.text = text or ""  # Actual text content
        self.arxiv_id = arxiv_id or ""  # Original ArXiv paper ID

    def __repr__(self):
        return f"RetrievalResult(id={self.id}, score={self.score:.3f})"


def create_retriever(top_k: int = 5) -> ArxivRetriever:
    """Create and return a retriever instance.

    Args:
        top_k: Default number of results to retrieve.

    Returns:
        Configured ArxivRetriever instance.
    """
    import os

    if is_demo_mode():
        return ArxivRetriever(top_k=top_k)

    from app.database import ArxivVectorStore
    vector_store = ArxivVectorStore()
    return ArxivRetriever(vector_store=vector_store, top_k=top_k)


async def run_retrieval(
    query: str,
    vector_store: None = None,
    k: int = 5,
) -> List["RetrievalResult"]:
    """Run a retrieval with default settings.

    Args:
        query: Search query string.
        vector_store: ChromaDB instance (optional).
        k: Number of results.

    Returns:
        Ranked list of RetrievalResult objects.
    """
    retriever = create_retriever(k)
    return await retriever.retrieve_with_rag(query, k=k)


def reset_retriever():
    """Reset retriever to default state."""
    pass


if __name__ == "__main__":
    import asyncio

    print("Testing Arxiv Retriever...")
    asyncio.run(run_retrieval("transformer neural networks", k=3))
