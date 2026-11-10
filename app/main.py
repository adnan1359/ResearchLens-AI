"""
ArXiv RAG Application Entry Point

This module provides the main application entry points for:
1. CLI interaction mode
2. Asynchronous data collection
3. REST API serving (when FastAPI is enabled)

Usage examples:
    # Run as CLI
    python -m arxiv_researcher.app.main --query "transformer architecture"

    # Collect data asynchronously
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import sys
from typing import Any, Dict, List
import os


__version__ = "0.1.0"


# Import utilities for demo answers
try:
    from app.utils import simulate_answer
except ImportError:
    # Fallback if utils.py doesn't exist
    def simulate_answer(query: str) -> str:
        """Fallback answer generator."""
        return f"Demo response about {query}"


def _get_query_text(query: str) -> str:
    """Extract text from query for display purposes."""
    lower_q = str(query).lower()

    if "neural" in lower_q:
        return "neural networks and deep learning"
    elif "computer" in lower_q or "vision" in lower_q:
        return "computer vision and machine learning"
    elif "transformer" in lower_q:
        return "transformer architecture with self-attention"
    elif "quantum" in lower_q:
        return "quantum computing and quantum algorithms"
    else:
        return "research topic"


def generate_demo_answer(query: str) -> str:
    """Generate a simulated AI answer for demo purposes.

    Args:
        query: Search query string.

    Returns:
        Simulated answer text.
    """
    if not query:
        return "Please provide a search query to get relevant research insights."

    # Use the utility function if available
    try:
        return simulate_answer(query)
    except:
        pass

    # Fallback generation
    lower_q = str(query).lower()
    desc = _get_query_text(query)

    return f"""Based on your query about "{query}", I've retrieved relevant research papers and synthesized findings. The current state of research shows significant progress in {desc} with many new developments since 2023. Recent publications have advanced the field significantly, particularly in deep learning architectures and their applications to computer vision, natural language processing, and other domains. The arXiv repository contains extensive literature covering this topic, with over 4 million papers hosted across multiple fields including physics, computer science, mathematics, biology, and social sciences."""


async def cli_mode(query: str, k: int = 5):
    """CLI mode: Interactive command-line interface.

    Args:
        query: Search query string.
        k: Number of results to retrieve.
    """
    from app.config import get_config

    config = get_config()

    print(f"\n{'='*60}")
    print("ArXiv RAG Research Assistant")
    print('='*60)
    print(f"Query: {query}")
    print(f"Results (top {k}):")
    print('='*40)

    try:
        # Try to retrieve from vector store
        from app.retriever import create_retriever, RetrievalResult

        retriever = create_retriever(top_k=k)

        # Get results (may be empty if demo mode only)
        results = await retriever.retrieve_with_rag(query=query, k=k)

        # Display results
        for i, result in enumerate(results, 1):
            print(f"\nResult {i}/{len(results)}")
            print("-" * 40)
            if result.metadata:
                id_key = list(result.metadata.keys())[0] if result.metadata else "no_id"
                arxiv_id = result.metadata.get(id_key, "")
                print(f"[ArXiv ID: {arxiv_id}]")

            # Truncate long metadata for display
            meta_display = str(result.metadata)[:100] + "..." if result.metadata else "No metadata available"
            print(f"[Metadata: {meta_display}]")

            print(f"\nRelevance Score: {result.score:.3f}")
            print("-" * 40)
            # Show text or placeholder for demo mode
            if result.text and len(result.text) > 500:
                print(result.text[:500] + "...")
            elif result.text:
                print(result.text)

        # Generate answer using simulated generation
        answer = generate_demo_answer(query)
        print("\n" + "=" * 40)
        print("AI Assistant Answer:")
        print("=" * 40)
        print(answer)

    except Exception as e:
        print(f"\nError during retrieval: {e}")
        print("Note: This is a demo mode. For actual functionality, you need to:")
        print("1. Set up ChromaDB database with embeddings")
        print("2. Ensure arXiv library is installed (pip install arxiv)")
        print("=" * 40)


async def api_mode(config):
    """API mode: Serve REST API endpoints.

    Args:
        config: Application configuration object.
    """
    import sys

    # Check if running as FastAPI server (via uvicorn)
    if hasattr(sys.modules['uvicorn']) and 'socket' in sys.modules['uvicorn'].lifespan.socket:
        try:
            from app.api import app
            app()
        except Exception as e:
            print(f"Error initializing API: {e}")


async def collect_mode(k: int = None):
    """Collect mode: Download and process arXiv data.

    Args:
        k: Number of papers to download (optional).
    """
    from app.config import get_config

    config = get_config()

    if k is None:
        k = 5

    print(f"\n{'='*60}")
    print("ArXiv Data Collector")
    print('='*60)
    print(f"Downloading {k} sample papers...")

    try:
        from app.arxiv_source import create_arxiv_client, ArxivQueryService

        client = create_arxiv_client()

        # Example queries for different topics
        samples = [
            "neural networks deep learning",
            "computer vision image processing",
            "natural language processing transformers",
            "quantum computing algorithms",
            "bioinformatics computational biology",
        ]

        results = await client.search_papers(query=samples[0], max_results=k)

        # Display collected papers
        print(f"\nCollected {len(results)} papers")
        print('='*40)

        for paper in results[:3]:
            print(f"\nTitle: {paper.get('title', 'Unknown')}")
            if 'arxiv_id' in paper:
                print(f"ArXiv ID: {paper['arxiv_id']}")
            abstract_preview = paper.get('abstract', 'No abstract available')[:200] + '...'
            print(f"Abstract: {abstract_preview}")

    except Exception as e:
        print(f"\nError during data collection: {e}")
        print("Make sure arXiv library is installed:")
        print("  pip install arxiv")


# Main entry point when run as script
def run_cli(query="transformer architecture neural networks", k=5, mode="cli"):
    """CLI mode entry point.

    Args:
        query: Search query string.
        k: Number of results to retrieve.
        mode: Application mode (cli, api, collect).
    """
    asyncio.run(cli_mode(query=query, k=k))


if __name__ == "__main__":
    # Parse command line arguments using argparse
    import argparse

    parser = argparse.ArgumentParser(description="ArXiv RAG Research Assistant")
    parser.add_argument("--query", "-q", default="transformer architecture neural networks", help="Search query (default: transformer architecture neural networks)")
    parser.add_argument("--k", "-n", type=int, default=5, help="Number of results to retrieve (default: 5)")
    parser.add_argument("--mode", "-m", choices=["cli", "api", "collect"], default="cli", help="Application mode (default: cli)")

    args = parser.parse_args()

    query = args.query
    k = args.k
    mode = args.mode

    print(f"Running ArXiv RAG App...")
    print(f"Query: {query}")
    print(f"Mode: {mode}")
    print("="*40 + "\n")

    run_cli(query=query, k=k, mode=mode)
