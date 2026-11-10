"""
ArXiv Vector Database Management

This module handles ChromaDB connection, initialization, and operations.
Provides efficient storage and retrieval of arXiv paper embeddings.
"""

from typing import Any, Dict, List, Optional
import chromadb
import numpy as np


class ArxivVectorStore:
    """ChromaDB instance for storing arXiv paper chunks."""

    def __init__(self, db_path: str = "chroma.db", dimensions: int = 1536):
        """Initialize ChromaDB collection for arXiv documents.

        Args:
            db_path: Path to the ChromaDB database file.
            dimensions: Dimensionality of embeddings (default: 1536 for BGE models).
        """
        self.dimensions = dimensions
        self._client = None
        self._collection = None

        try:
            # Try local first, fall back to default path
            db_uri = db_path if db_path else "chroma.db"

            self._client = chromadb.Client(db_uri)
            self._collection = self._client.get_or_create_collection(
                name="arxiv_chunks",
                metadata={"dimensions": dimensions}
            )
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            # Fallback to in-memory for demo
            import chromadb
            self._client = chromadb.Client()
            self._collection = self._client.get_or_create_collection(
                name="arxiv_chunks",
                metadata={"dimensions": dimensions}
            )

    def add_embeddings(self, embeddings: List[np.ndarray], metadatas: List[Dict]) -> int:
        """Add document embeddings to the collection.

        Args:
            embeddings: List of numpy arrays with shape (dimension,) or (batch, dimension).
            metadatas: List of metadata dictionaries for each embedding.

        Returns:
            Number of added documents.
        """
        if not self._collection:
            print("Warning: Collection not initialized, skipping.")
            return 0

        # Handle batch embedding
        if len(embeddings) > 1:
            embeddings = [np.array(e).reshape(-1) for e in embeddings]

        ids = list(range(len(metadatas)))

        result = self._collection.add(
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        return len(ids)

    def query(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        filters: Optional[Dict] = None,
        where: Optional[Dict] = None,
        limit: int = None,
        include_texts: bool = True,
    ) -> Any:
        """Query similar document chunks.

        Args:
            query_embedding: Query embedding vector.
            k: Maximum number of results to return.
            filters: Optional filters for retrieval (e.g., {'category': 'cs.AI'}).
            where: Alternative filtering syntax.
            limit: Override maximum results.
            include_texts: Whether to include document text in results.

        Returns:
            Dict with ['results' and 'distances'].
        """
        if not self._collection:
            print("Warning: Collection not initialized, returning empty results.")
            return {
                "results": [],
                "distances": [],
            }

        results = self._collection.query(
            query_embeddings=[query_embedding],
            where=where or filters,
            size=min(k or 50, 100),
            include=["metadatas", "documents"] if include_texts else ["metadatas"],
        )
        return results

    def search_with_filters(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        categories: Optional[List[str]] = None,
        year_range: Optional[tuple] = None,
    ) -> Any:
        """Search with arXiv paper-specific filters.

        Args:
            query_embedding: Query embedding.
            k: Number of results.
            categories: List of CS categories to filter by.
            year_range: Tuple (start_year, end_year) for publication filtering.

        Returns:
            Filtered query results.
        """
        # Build filter dict from arguments
        filters = {}

        if categories:
            filters["categories_in"] = {category.lower() for category in categories}

        if year_range:
            filters["metadatas.filters.year_range"] = (year_range[0], year_range[1])

        result = self.query(
            query_embedding=query_embedding,
            k=k,
            filters=filters or None,
        )
        return result

    def delete_batch(self, ids: List[str]) -> int:
        """Delete document embeddings by IDs.

        Args:
            ids: List of document IDs to delete.

        Returns:
            Number of deleted documents.
        """
        if not self._collection:
            print("Warning: Collection not initialized.")
            return 0

        result = self._collection.delete(ids=ids)
        return result.deleted or 0


class ArxivMetadata:
    """Schema for storing arXiv paper metadata."""

    def __init__(self):
        # Define the fields we track for each paper/chunk
        self.fields = {
            "id": str,
            "title": str,
            "abstract": str,
            "category": str,  # e.g., "cs.AI", "q-bio"
            "year": int,
            "authors": list,  # List of author dicts with name, affiliation
            "source_url": str,
            "arxiv_id": str,
        }


def reset_vector_store(db_path: Optional[str] = None) -> None:
    """Reset the vector store to empty state.

    Useful for testing and starting fresh.
    """
    if db_path:
        import shutil
        import os

        if os.path.exists(db_path):
            shutil.rmtree(db_path)
    else:
        print("No specific path given, skipping reset.")


def init_vector_store(
    db_path: str = "chroma.db",
    dimensions: int = 1536,
) -> ArxivVectorStore:
    """Initialize and return a vector store instance.

    Args:
        db_path: Path for the ChromaDB database file.
        dimensions: Embedding dimensionality.

    Returns:
        Initialized ArxivVectorStore instance.
    """
    return ArxivVectorStore(db_path, dimensions)
