import os
import streamlit as st

from embeddings.embedder import Embedder
from rag.search import search_similar_chunks
from rag.prompt_builder import build_rag_prompt
from llm.client import LocalLLMClient

DOCUMENTS_DIR = "data/documents"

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

embedder, llm = load_services()

if "messages" not in st.session_state:
    st.session_state.messages = []

pdf_files = [
    file for file in os.listdir(DOCUMENTS_DIR)
    if file.endswith(".pdf")
]

with st.sidebar:
    st.subheader("📚 Knowledge Base")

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
            prompt = build_rag_prompt(question, relevant_chunks)
            answer = llm.ask(prompt)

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