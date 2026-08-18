import socket

from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"


def can_reach_hugging_face():
    try:
        socket.create_connection(("huggingface.co", 443), timeout=3).close()
        return True
    except OSError:
        return False


class Embedder:
    def __init__(self):
        print("Loading embedding model...")
        local_files_only = not can_reach_hugging_face()

        try:
            self.model = SentenceTransformer(
                MODEL_NAME,
                local_files_only=local_files_only
            )
        except Exception as exc:
            raise RuntimeError(
                "Embedding model could not be loaded. Connect to the internet "
                f"once and run `python3 -m app.ingest` so {MODEL_NAME} can be "
                "downloaded, then the app can reuse the cached model."
            ) from exc
        print("Embedding model loaded!")

    def encode(self, texts):
        return self.model.encode(texts, convert_to_numpy=True)
