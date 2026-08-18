import json
import numpy as np

from app.database.sqlite_db import get_all_chunks


def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    denominator = np.linalg.norm(vec1) * np.linalg.norm(vec2)

    if denominator == 0:
        return 0.0

    return np.dot(vec1, vec2) / denominator


def search_similar_chunks(question, embedder, top_k=3):
    question_embedding = embedder.encode([question])[0]

    rows = get_all_chunks()

    if not rows:
        return []

    results = []

    for chunk_id, text, embedding_json, source, chunk_index in rows:
        chunk_embedding = json.loads(embedding_json)

        score = cosine_similarity(question_embedding, chunk_embedding)

        results.append({
            "id": chunk_id,
            "text": text,
            "score": score,
            "source": source,
            "chunk_index": chunk_index
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]
