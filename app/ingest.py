import os
from pathlib import Path

from app.utils.pdf_reader import read_pdf
from app.rag.chunker import chunk_text
from app.embeddings.embedder import Embedder
from app.database.sqlite_db import create_table, save_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


def collect_pdf_chunks(documents_dir=DOCUMENTS_DIR):
    documents_dir.mkdir(parents=True, exist_ok=True)

    all_chunks = []

    for filename in sorted(os.listdir(documents_dir)):
        if filename.lower().endswith(".pdf"):
            pdf_path = documents_dir / filename

            print(f"Processing: {filename}")

            text = read_pdf(pdf_path)
            chunks = chunk_text(text)

            for index, chunk in enumerate(chunks, start=1):
                all_chunks.append({
                    "text": chunk,
                    "source": filename,
                    "chunk_index": index
                })

    return all_chunks


def ingest_documents(documents_dir=DOCUMENTS_DIR):
    print("Reading PDF files...")
    all_chunks = collect_pdf_chunks(documents_dir)

    print(f"Total chunks: {len(all_chunks)}")

    if not all_chunks:
        raise RuntimeError("No readable PDF chunks found in data/documents.")

    print("Creating embeddings...")
    embedder = Embedder()

    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = embedder.encode(texts)

    print("Saving to database...")
    create_table()
    save_chunks(all_chunks, embeddings)

    print("Ingestion completed successfully!")
    return len(all_chunks)


def main():
    try:
        ingest_documents()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
