import json
import os
import sqlite3
from typing import Any, Dict, List

import sqlite_vec

from config import settings

# Path to the SQLite database file relative to this module
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/research.db"))


def get_connection() -> sqlite3.Connection:
    """Create a SQLite connection with the sqlite_vec extension loaded.

    Uses the ``sqlite_vec`` Python package to locate the loadable extension,
    so no system-level library path configuration is needed.
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.enable_load_extension(True)
    conn.load_extension(sqlite_vec.loadable_path())
    conn.enable_load_extension(False)
    return conn


def get_vec_dim() -> int:
    """Get the vector dimension from settings (dynamic, not hardcoded)."""
    return settings.vec_dim


def init_db() -> None:
    """Initialise the local research database, creating tables if missing."""
    conn = get_connection()
    cur = conn.cursor()

    # Core relational tables
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS papers (
            paper_id TEXT PRIMARY KEY,
            title TEXT,
            authors TEXT,
            abstract TEXT,
            year INTEGER,
            venue TEXT,
            citation_count INTEGER DEFAULT 0,
            pdf_path TEXT,
            namespace TEXT,
            is_parsed INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS parent_chunks (
            parent_id TEXT PRIMARY KEY,
            paper_id TEXT,
            section_title TEXT,
            content TEXT,
            page_start INTEGER,
            namespace TEXT
        );

        CREATE TABLE IF NOT EXISTS child_chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            parent_id TEXT,
            paper_id TEXT,
            content TEXT,
            chunk_type TEXT,
            page_number INTEGER,
            bbox TEXT,
            namespace TEXT
        );

        CREATE TABLE IF NOT EXISTS paper_citations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_paper_id TEXT,
            cited_title TEXT,
            cited_arxiv_id TEXT,
            raw_reference TEXT
        );
        """
    )

    # Virtual tables – vector search (vec0) and full-text search (fts5)
    # Vector dimension is dynamic from config (embedding_dim)
    vec_dim = get_vec_dim()
    cur.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding float[{vec_dim}]
        );
        """
    )
    cur.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(
            chunk_id UNINDEXED,
            content,
            section_title
        );
        """
    )

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# CRUD helpers
# ---------------------------------------------------------------------------

def insert_paper(conn: sqlite3.Connection, paper: Dict[str, Any]) -> None:
    """Insert or replace a paper record."""
    sql = """
        INSERT OR REPLACE INTO papers (
            paper_id, title, authors, abstract, year, venue,
            citation_count, pdf_path, namespace, is_parsed
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    conn.execute(sql, (
        paper.get("paper_id"),
        paper.get("title"),
        paper.get("authors"),
        paper.get("abstract"),
        paper.get("year"),
        paper.get("venue"),
        paper.get("citation_count", 0),
        paper.get("pdf_path"),
        paper.get("namespace"),
        paper.get("is_parsed", 0),
    ))
    conn.commit()


def insert_parent_chunk(conn: sqlite3.Connection, chunk: Dict[str, Any]) -> None:
    """Insert or replace a parent chunk."""
    sql = """
        INSERT OR REPLACE INTO parent_chunks (
            parent_id, paper_id, section_title, content, page_start, namespace
        ) VALUES (?, ?, ?, ?, ?, ?)
    """
    conn.execute(sql, (
        chunk.get("parent_id"),
        chunk.get("paper_id"),
        chunk.get("section_title"),
        chunk.get("content"),
        chunk.get("page_start"),
        chunk.get("namespace"),
    ))
    conn.commit()


def insert_child_chunk(conn: sqlite3.Connection, chunk: Dict[str, Any]) -> int:
    """Insert a child chunk and return its auto-generated ``chunk_id``.

    ``bbox`` is stored as a JSON string.
    """
    bbox = chunk.get("bbox")
    if isinstance(bbox, (list, dict)):
        bbox_str = json.dumps(bbox)
    elif bbox is not None:
        bbox_str = str(bbox)
    else:
        bbox_str = ""

    sql = """
        INSERT INTO child_chunks (
            parent_id, paper_id, content, chunk_type, page_number, bbox, namespace
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    cur = conn.cursor()
    cur.execute(sql, (
        chunk.get("parent_id"),
        chunk.get("paper_id"),
        chunk.get("content"),
        chunk.get("chunk_type"),
        chunk.get("page_number"),
        bbox_str,
        chunk.get("namespace"),
    ))
    conn.commit()
    return cur.lastrowid


def insert_vec_chunk(conn: sqlite3.Connection, chunk_id: int, embedding: List[float]) -> None:
    """Serialize a float32 embedding via ``sqlite_vec`` and store it."""
    from sqlite_vec import serialize_float32
    blob = serialize_float32(embedding)
    conn.execute(
        "INSERT OR REPLACE INTO vec_chunks (chunk_id, embedding) VALUES (?, ?)",
        (chunk_id, blob),
    )
    conn.commit()


def insert_fts_chunk(conn: sqlite3.Connection, chunk_id: int, content: str, section_title: str) -> None:
    """Index a chunk for full-text search."""
    conn.execute(
        "INSERT INTO fts_chunks (chunk_id, content, section_title) VALUES (?, ?, ?)",
        (chunk_id, content, section_title),
    )
    conn.commit()


def insert_citation(conn: sqlite3.Connection, citation: Dict[str, Any]) -> None:
    """Insert a citation record."""
    sql = """
        INSERT INTO paper_citations (
            source_paper_id, cited_title, cited_arxiv_id, raw_reference
        ) VALUES (?, ?, ?, ?)
    """
    conn.execute(sql, (
        citation.get("source_paper_id"),
        citation.get("cited_title"),
        citation.get("cited_arxiv_id"),
        citation.get("raw_reference"),
    ))
    conn.commit()


if __name__ == "__main__":
    init_db()
    print("DB initialised at", DB_PATH)