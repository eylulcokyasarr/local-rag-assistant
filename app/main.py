from embeddings.embedder import Embedder
from rag.search import search_similar_chunks
from rag.prompt_builder import build_rag_prompt
from llm.client import LocalLLMClient

embedder = Embedder()
llm = LocalLLMClient()

print("Local RAG Assistant started. Type 'exit' to quit.")

while True:
    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    relevant_chunks = search_similar_chunks(
        question,
        embedder,
        top_k=3
    )

    prompt = build_rag_prompt(
        question,
        relevant_chunks
    )

    answer = llm.ask(prompt)

    print("\nAI:")
    print(answer)

    print("\nSources:")
    for chunk in relevant_chunks:
        print(
            f"- {chunk['source']} | Chunk {chunk['chunk_index']} | Similarity: {chunk['score']:.3f}"
        )