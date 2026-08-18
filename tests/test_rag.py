import unittest

from app.rag.chunker import chunk_text
from app.rag.search import cosine_similarity


class RagTests(unittest.TestCase):
    def test_chunk_text_splits_with_overlap(self):
        chunks = chunk_text("abcdefghij", chunk_size=6, overlap=2)

        self.assertEqual(chunks, ["abcdef", "efghij"])

    def test_chunk_text_ignores_empty_text(self):
        self.assertEqual(chunk_text("   "), [])

    def test_cosine_similarity_handles_zero_vectors(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 1]), 0.0)

    def test_cosine_similarity_scores_identical_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 2], [1, 2]), 1.0)


if __name__ == "__main__":
    unittest.main()
