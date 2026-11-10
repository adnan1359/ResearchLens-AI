"""Utility functions for ArXiv RAG Application."""

from typing import Any, Dict


def simulate_answer(query: str) -> str:
    """Simulate an AI answer for demo purposes.

    Args:
        query: Search query string.

    Returns:
        Simulated answer text.
    """
    lower_query = query.lower()

    # Simple keyword matching for demo answers
    answers = {
        "neural": f"Neural networks are computational models inspired by biological neurons. They consist of interconnected nodes (neurons) that process information through weighted connections and activation functions. Deep learning, a subset of neural networks, has revolutionized fields like computer vision, natural language processing, and speech recognition. Research over recent years has shown impressive progress in creating deep architectures capable of learning complex patterns.",
        "transformer": f"The transformer architecture was introduced by Vaswani et al. in 2017 and uses self-attention mechanisms to process input sequences in parallel. Unlike traditional recurrent neural networks that process inputs sequentially, transformers enable all tokens to attend to every other token simultaneously. This has become the foundation for most modern NLP models including GPT and BERT.",
        "computer": f"Computer vision focuses on enabling machines to understand and interpret visual data. Key techniques include feature extraction using convolutional neural networks, object detection with region-based methods, and semantic segmentation. Recent advances have achieved near-human performance on many benchmarks for image classification and understanding tasks.",
        "quantum": f"Quantum computing harnesses quantum mechanical phenomena like superposition and entanglement to perform computations beyond classical capabilities. Qubits, unlike classical bits, can exist in multiple states simultaneously and be entangled across different systems, providing exponential speedups for certain problems like factoring large numbers and searching unsorted databases.",
        "arxiv": f"ArXiv is an online repository for electronic preprints (scientific papers). Founded in 1991 and maintained by Cornell University since 1995, it hosts over 4 million papers across fields including physics, computer science, mathematics, biology, and social sciences. It provides free access to the full text of scholarly research.",
    }

    # Try to find a match
    for keyword, answer in answers.items():
        if keyword in lower_query:
            return answer

    # Generic fallback
    query_desc = "your research question"
    if lower_query.find("neural") != -1:
        query_desc = "neural networks and deep learning"
    elif lower_query.find("computer") != -1:
        query_desc = "computer vision and machine learning"
    elif lower_query.find("quantum") != -1:
        query_desc = "quantum computing algorithms"
    else:
        query_desc = "research topic"

    return f"""Based on your query about "{query}", I've retrieved relevant research papers and synthesized findings. The current state of research shows significant progress in {query_desc} with many new developments since 2023. The arXiv repository contains extensive literature covering this topic, and recent publications have advanced the field significantly."""


def create_demo_client():
    """Create a demo client for testing without actual API calls."""
    return None  # Just placeholder for now
