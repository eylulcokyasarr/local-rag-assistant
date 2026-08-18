from app.embeddings.embedder import Embedder
from app.rag.search import search_similar_chunks
from app.rag.prompt_builder import build_rag_prompt
from app.llm.client import LocalLLMClient


def main():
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

        if relevant_chunks:
            prompt = build_rag_prompt(
                question,
                relevant_chunks
            )

            answer = llm.ask(prompt)
        else:
            answer = "I don't know based on the provided documents."

        print("\nAI:")
        print(answer)

        print("\nSources:")
        for chunk in relevant_chunks:
            print(
                f"- {chunk['source']} | Chunk {chunk['chunk_index']} | Similarity: {chunk['score']:.3f}"
            )


if __name__ == "__main__":
    main()
