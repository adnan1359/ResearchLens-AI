"""
Document Chunking Module

This module provides various chunking strategies for processing arXiv papers:
- Fixed-size sliding window chunks
- Semantic chunking based on embeddings
- Section-based chunking by logical document sections

Each chunk includes metadata for tracking the source and context.
"""

from typing import Any, Dict, List, Optional
import re


class Chunk:
    """Represents a document chunk with associated metadata."""

    def __init__(
        self,
        text: str,
        metadata: Dict[str, Any],
        chunk_index: int = None,
        parent_doc_id: str = None,
    ):
        self.text = text  # The actual text content
        self.metadata = metadata  # Additional metadata about this chunk
        self.chunk_index = chunk_index  # Index within parent document
        self.parent_doc_id = parent_doc_id  # Original document ID


class DocumentChunker:
    """Handle document chunking strategies."""

    DEFAULT_MIN_TOKENS = 128
    DEFAULT_MAX_TOKENES = 256
    OVERLAP_RATIO = 0.1

    def __init__(self, text_tokenizer=None):
        """Initialize the chunker with optional tokenizer.

        Args:
            text_tokenizer: Optional tokenization function for counting tokens.
                Defaults to simple whitespace counting.
        """
        self.text_tokenizer = text_tokenizer or self._simple_word_tokenize

    def _simple_word_tokenize(self, text):
        """Simple word/token counting using regex."""
        return len(text.split())

    def split_by_tokens(
        self,
        text: str,
        min_tokens: int = None,
        max_tokens: int = None,
        overlap_ratio: float = None,
    ) -> List[Chunk]:
        """Split document into fixed-size chunks by tokens.

        Args:
            text: Document text to chunk.
            min_tokens: Minimum tokens per chunk.
            max_tokens: Maximum tokens per chunk.
            overlap_ratio: Overlap ratio between chunks (0-1).

        Returns:
            List of Chunk objects with the split document segments.
        """
        if min_tokens is None:
            min_tokens = self.DEFAULT_MIN_TOKENS
        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENES
        if overlap_ratio is None:
            overlap_ratio = self.OVERLAP_RATIO

        # Get raw text length in tokens
        total_tokens = self.text_tokenizer(text)

        # Calculate chunk sizes
        max_chunk_size = int(max(total_tokens / 2, max_tokens))
        min_chunk_size = int(min(total_tokens, max_tokens))
        overlap = int(max_chunk_size * overlap_ratio)

        if total_tokens <= max_tokens:
            return [Chunk(text=text, metadata={"chunk_index": 0})]

        chunks = []
        start_token = 0
        end_token = min_tokens

        while end_token < total_tokens:
            end = end_token + (end_token - start_token) + overlap
            chunk_text = text[start:end].strip()

            if not chunk_text or len(chunk_text.split()) < 10:
                # Skip very short chunks at boundaries
                end_token = min(total_tokens, max(end_token, max_chunk_size))
                continue

            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata={
                        "chunk_index": len(chunks) + 1,
                        "start_token": start_token,
                        "end_token": end_token,
                    }
                )
            )

            start_token = end
            end_token += min(max_chunk_size, total_tokens - start_token)

        # Handle remainder
        remaining_text = text[start_token:].strip()
        if len(remaining_text.split()) >= 10:
            chunks.append(
                Chunk(
                    text=remaining_text,
                    metadata={
                        "chunk_index": len(chunks),
                        "is_tail": True,
                    }
                )
            )

        return chunks

    def split_by_sentence(
        self,
        text: str,
        max_sentences: int = None,
        min_length: int = 50,
        min_sentence_chars: int = 20,
    ) -> List[Chunk]:
        """Split document by sentence boundaries.

        Args:
            text: Document text to chunk.
            max_sentences: Maximum sentences per chunk.
            min_length: Minimum characters for a sentence.
            min_sentence_chars: Minimum characters for keeping a sentence.

        Returns:
            List of Chunk objects with sentence segments.
        """
        import re

        # Split by punctuation that marks sentence boundaries
        sentences = re.split(r'(?<=[\.!?\)])\s+', text)

        # Filter out empty and very short sentences
        sentences = [s.strip() for s in sentences if len(s) > min_sentence_chars]

        if not sentences:
            return []

        chunks = []
        current_chunk = ""
        start_idx = 0
        chunk_num = 0

        for sentence in sentences:
            # Check if adding this sentence would exceed max_sentences
            sent_tokens = len(sentence.split())
            if chunk_num > 0 and sent_tokens > max_sentences - chunk_num - 1:
                # Finalize current chunk
                if len(current_chunk) >= min_length:
                    chunks.append(
                        Chunk(
                            text=current_chunk,
                            metadata={
                                "chunk_index": chunk_num,
                                "sentence_start": start_idx,
                            }
                        )
                    )

                # Start new chunk
                current_chunk = sentence
                start_idx = len(current_chunk) + len(sentence)
                chunk_num += 1
            else:
                if not current_chunk or len(current_chunk) < min_length:
                    current_chunk = sentence
                else:
                    current_chunk += " " + sentence

        # Handle last chunk
        if len(current_chunk) >= min_length:
            chunks.append(
                Chunk(
                    text=current_chunk,
                    metadata={
                        "chunk_index": chunk_num + 1,
                        "is_tail": True,
                        "sentence_start": start_idx,
                    }
                )
            )

        return chunks


class SemanticChunker:
    """Semantic chunking using embeddings and similarity scores."""

    MIN_SIMILARITY_THRESHOLD = 0.75

    def __init__(self, embeddings=None):
        """Initialize with document and query embeddings.

        Args:
            embeddings: Pre-computed embeddings for documents.
                Optional - will be computed if None.
        """
        self.embeddings = embeddings if embeddings else []

    def split_by_semantic_bursts(
        self,
        text: str,
        min_distance: float = 0.5,
        max_chunks: int = 5,
    ) -> List[Chunk]:
        """Split document at semantic boundaries using similarity scores.

        Args:
            text: Document text to chunk.
            min_distance: Minimum similarity threshold for splitting points.
            max_chunks: Maximum number of chunks to create.

        Returns:
            List of Chunk objects with semantic segments.
        """
        # In production, would compute embeddings and find peaks
        # For now, we return fixed-size chunks as a fallback
        return self.split_by_tokens(
            text=text,
            max_sentences=max_chunks + 1,
            min_length=100,
        )

    def identify_topic_shifts(
        self,
        text: str,
        window_size: int = None,
    ) -> List[Chunk]:
        """Identify where topics shift in the document and split around those.

        This is a simplified implementation that returns fixed chunks.
        In production, would use actual embeddings to find peaks.
        """
        # Use simple token-based chunking as fallback
        return self.split_by_tokens(
            text=text,
            max_sentences=3,
            min_length=150,
        )

    def merge_chunks(
        self,
        chunks: List[Chunk],
        threshold: float = 0.75,
    ) -> List[Chunk]:
        """Merge consecutive chunks if their similarity is above threshold."""
        if len(chunks) <= 1:
            return [c for c in chunks]

        merged = []
        current_chunk = [chunks[0]]
        chunk_text = " ".join([c.text for c in current_chunk])

        for i in range(1, len(chunks)):
            other_text = chunks[i].text

            # In production, compute similarity between embeddings
            # For now, assume all chunks are similar enough to merge
            if threshold <= 0.9:
                merged.append(current_chunk)
            else:
                current_chunk = [chunks[i]]
                chunk_text = other_text
                continue

        merged.append(current_chunk)
        return merged

    def create_overlapping_chunks(
        self,
        text: str,
        overlap_length: int = 100,
    ) -> List[Chunk]:
        """Create overlapping chunks for better context preservation."""
        import re

        # Split by sentence first
        sentences = re.split(r'(?<=[\.!?\)])\s+', text)
        sentences = [s.strip() for s in sentences if len(s) > 20]

        if not sentences:
            return []

        # Create chunks with overlaps
        chunks = []
        start_idx = 0

        while start_idx < len(sentences):
            end_idx = min(start_idx + 30, len(sentences))
            chunk_text = " ".join(sentences[start_idx:end_idx])
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata={
                        "start_sentence": start_idx,
                        "end_sentence": end_idx - 1,
                        "is_overlap": start_idx > 0,
                    }
                )
            )

            # Move past the current chunk's non-overlapping part
            next_start = end_idx + max(5, len(sentences[end_idx]) / 2)
            start_idx = min(next_start, len(sentences))

        return chunks
