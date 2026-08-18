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
- FastAPI endpoint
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
- FastAPI

## Setup

Create and activate the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

The embedding model (`all-MiniLM-L6-v2`) is downloaded from Hugging Face the first time ingestion runs. Connect to the internet once before running ingestion.

Microsoft Foundry Local must also be installed and Phi-4 Mini must be running before asking questions.

## Quick Start

Run the model in one terminal and keep it open:

```bash
foundry model run Phi-4-mini-instruct-generic-gpu:5
```

In a second terminal, start the app:

```bash
source .venv/bin/activate
.venv/bin/python -m app.ingest
.venv/bin/python -m streamlit run app/web_app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

## Add Documents

You can add PDFs from the Streamlit sidebar and click **Index documents**.

You can also copy PDF files manually into:

```text
data/documents/
```

Then build the local SQLite knowledge base from the terminal:

```bash
.venv/bin/python -m app.ingest
```

## Run the Streamlit App

```bash
.venv/bin/python -m streamlit run app/web_app.py
```

## Run the API

```bash
.venv/bin/python -m uvicorn app.api:app --reload
```

Then send a POST request to:

```text
http://127.0.0.1:8000/ask
```

Example body:

```json
{
  "question": "What is retrieval augmented generation?"
}
```

## Common Issue

On macOS, `python` may not exist even when Python is installed. This project uses the virtual environment's Python directly:

```bash
.venv/bin/python -m app.ingest
.venv/bin/python -m streamlit run app/web_app.py
```

If Streamlit opens but shows a Foundry Local error, start the local model in a separate terminal and keep that terminal open:

```bash
foundry model run Phi-4-mini-instruct-generic-gpu:5
```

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
