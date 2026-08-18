from fastapi import FastAPI
from pydantic import BaseModel

from app.embeddings.embedder import Embedder
from app.rag.search import search_similar_chunks
from app.rag.prompt_builder import build_rag_prompt
from app.llm.client import LocalLLMClient

app = FastAPI(title="Local RAG API")


class Question(BaseModel):
    question: str


embedder = None
llm = None


def get_services():
    global embedder
    global llm

    if embedder is None:
        embedder = Embedder()

    if llm is None:
        llm = LocalLLMClient()

    return embedder, llm


@app.get("/")
def root():
    return {"message": "Local RAG API is running"}


@app.post("/ask")
def ask(question: Question):
    embedder, llm = get_services()

    relevant_chunks = search_similar_chunks(
        question.question,
        embedder,
        top_k=2
    )

    prompt = build_rag_prompt(
        question.question,
        relevant_chunks
    )

    answer = llm.ask(prompt)

    sources = []

    for chunk in relevant_chunks:
        sources.append({
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"],
            "similarity": round(float(chunk["score"]), 3)
        })

    return {
        "question": question.question,
        "answer": answer,
        "sources": sources
    }
