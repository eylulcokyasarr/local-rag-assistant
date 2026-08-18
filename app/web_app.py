import os
from pathlib import Path
import streamlit as st

from app.database.sqlite_db import count_chunks
from app.embeddings.embedder import Embedder
from app.ingest import ingest_documents
from app.rag.search import search_similar_chunks
from app.rag.prompt_builder import build_rag_prompt
from app.llm.client import LocalLLMClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="🤖",
    layout="centered"
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 6rem;
        max-width: 850px;
    }

    h1 {
        font-size: 2.4rem !important;
    }

    [data-testid="stSidebar"] {
        width: 270px !important;
    }

    [data-testid="stSidebarContent"] {
        padding-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_resource
def load_services():
    embedder = Embedder()
    llm = LocalLLMClient()
    return embedder, llm

if "messages" not in st.session_state:
    st.session_state.messages = []

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

pdf_files = [
    file for file in os.listdir(DOCUMENTS_DIR)
    if file.endswith(".pdf")
]

with st.sidebar:
    st.subheader("📚 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_path = DOCUMENTS_DIR / uploaded_file.name
            file_path.write_bytes(uploaded_file.getbuffer())

        st.success(f"{len(uploaded_files)} PDF file(s) saved.")

    if st.button("Index documents", type="primary", use_container_width=True):
        with st.spinner("Reading PDFs and rebuilding the local database..."):
            try:
                chunk_count = ingest_documents()
            except RuntimeError as exc:
                st.error(str(exc))
            else:
                st.success(f"Indexed {chunk_count} chunks.")
                st.cache_resource.clear()
                st.rerun()

    st.divider()

    if pdf_files:
        for file in pdf_files:
            st.caption(f"✅ {file}")
    else:
        st.warning("No PDFs found.")

    st.divider()

    if st.button("Clear chat", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

st.title("🤖 Local RAG Assistant")
st.caption("Ask questions based only on your local PDF documents.")

chunk_count = count_chunks()

if chunk_count == 0:
    st.warning("No indexed chunks found. Add PDFs and click Index documents.")
    st.stop()

try:
    embedder, llm = load_services()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask a question based on your PDFs...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            relevant_chunks = search_similar_chunks(question, embedder, top_k=2)

            if relevant_chunks:
                prompt = build_rag_prompt(question, relevant_chunks)
                answer = llm.ask(prompt)
            else:
                answer = "I don't know based on the provided documents."

        st.write(answer)

        with st.expander("Sources"):
            for chunk in relevant_chunks:
                st.write(
                    f"- {chunk['source']} | Chunk {chunk['chunk_index']} | Similarity: {chunk['score']:.3f}"
                )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
