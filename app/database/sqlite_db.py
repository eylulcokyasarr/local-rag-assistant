import sqlite3
import json


DB_PATH = "data/database/rag_database.db"


def create_table():
    conn = sqlite3.connect(DB_PATH)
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
    conn = sqlite3.connect(DB_PATH)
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
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT id, text, embedding, source, chunk_index FROM chunks")
    rows = cursor.fetchall()

    conn.close()
    return rows