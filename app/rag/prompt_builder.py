def build_rag_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join([chunk["text"] for chunk in chunks])

    prompt = f"""
You are a helpful AI assistant.

Answer the user's question using ONLY the context below.
If the answer is not in the context, say: "I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
    return prompt