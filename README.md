# Local RAG Assistant

A local Retrieval-Augmented Generation (RAG) assistant that answers questions based on PDF documents stored on the user's computer.

This project uses a local language model with Microsoft Foundry Local, semantic search with Sentence Transformers, and SQLite for local storage.

## Features

- Local PDF document reading
- Text chunking
- Embedding generation
- SQLite-based local knowledge base
- Semantic search using cosine similarity
- Local LLM response generation
- Source display with PDF filename and chunk number
- Streamlit web interface
- Multi-PDF support

## Technologies Used

- Python
- Microsoft Foundry Local
- Phi-4 Mini
- Sentence Transformers
- all-MiniLM-L6-v2
- SQLite
- Streamlit
- pypdf
- NumPy

## Project Structure

```text
local-rag-assistant/
├── app/
│   ├── database/
│   │   └── sqlite_db.py
│   ├── embeddings/
│   │   └── embedder.py
│   ├── llm/
│   │   └── client.py
│   ├── rag/
│   │   ├── chunker.py
│   │   ├── prompt_builder.py
│   │   └── search.py
│   ├── utils/
│   │   └── pdf_reader.py
│   ├── ingest.py
│   ├── main.py
│   └── web_app.py
├── data/
│   ├── documents/
│   └── database/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md