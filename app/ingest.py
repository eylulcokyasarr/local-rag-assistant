import os

from utils.pdf_reader import read_pdf
from rag.chunker import chunk_text
from embeddings.embedder import Embedder
from database.sqlite_db import create_table, save_chunks

DOCUMENTS_DIR = "data/documents"

all_chunks = []

print("Reading PDF files...")

for filename in os.listdir(DOCUMENTS_DIR):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(DOCUMENTS_DIR, filename)

        print(f"Processing: {filename}")

        text = read_pdf(pdf_path)
        chunks = chunk_text(text)

        for index, chunk in enumerate(chunks, start=1):
            all_chunks.append({
                "text": chunk,
                "source": filename,
                "chunk_index": index
            })

print(f"Total chunks: {len(all_chunks)}")

print("Creating embeddings...")
embedder = Embedder()
texts = [chunk["text"] for chunk in all_chunks]
embeddings = embedder.encode(texts)

print("Saving to database...")
create_table()
save_chunks(all_chunks, embeddings)

print("Ingestion completed successfully!")