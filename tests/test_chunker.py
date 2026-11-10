"""Test Chunker Module."""

from app.chunker import DocumentChunker, Chunk


def test_split_by_tokens():
    """Test fixed-size token chunking with overlap."""
    chunker = DocumentChunker()

    text = "The transformer architecture uses self-attention mechanisms to process input sequences in parallel. Unlike traditional recurrent neural networks that process inputs sequentially, transformers enable all tokens to attend to every other token simultaneously."

    chunks = chunker.split_by_tokens(
        text=text,
        min_tokens=200,
        max_tokens=300,
    )

    assert len(chunks) >= 1
    for chunk in chunks:
        assert hasattr(chunk, 'text')
        assert isinstance(chunk.text, str)


def test_create_chunk():
    """Test Chunk class instantiation."""
    chunk = Chunk(
        text="This is a sample text",
        metadata={"source": "test", "chunk_index": 1}
    )

    assert chunk.text == "This is a sample text"
    assert chunk.metadata["chunk_index"] == 1


if __name__ == "__main__":
    test_split_by_tokens()
    test_create_chunk()
    print("All tests passed!")
