import sqlite3
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "database" / "rag_database.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DROP TABLE IF EXISTS chunks")

    cursor.execute("""
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            embedding TEXT NOT NULL,
            source TEXT NOT NULL,
            chunk_index INTEGER NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_chunks(chunks, embeddings):
    conn = get_connection()
    cursor = conn.cursor()

    for chunk, embedding in zip(chunks, embeddings):
        cursor.execute(
            """
            INSERT INTO chunks (text, embedding, source, chunk_index)
            VALUES (?, ?, ?, ?)
            """,
            (
                chunk["text"],
                json.dumps(embedding.tolist()),
                chunk["source"],
                chunk["chunk_index"]
            )
        )

    conn.commit()
    conn.close()


def get_all_chunks():
    if not DB_PATH.exists():
        return []

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT id, text, embedding, source, chunk_index FROM chunks")
    except sqlite3.OperationalError:
        conn.close()
        return []

    rows = cursor.fetchall()

    conn.close()
    return rows


def count_chunks():
    if not DB_PATH.exists():
        return 0

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT COUNT(*) FROM chunks")
    except sqlite3.OperationalError:
        conn.close()
        return 0

    count = cursor.fetchone()[0]
    conn.close()

    return count
