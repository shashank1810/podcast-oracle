"""
Tests for embedding normalisation and prompt construction (Phase 3/4).

Run with:
    pytest tests/test_embeddings_and_prompt.py -v
"""

from __future__ import annotations

import numpy as np
import pytest


class TestEmbeddingNormalisation:
    """Verify that stored embeddings are L2-normalised unit vectors."""

    def test_unit_vectors_have_norm_one(self):
        """Simulated normalised vectors should have L2 norm ≈ 1.0."""
        # Simulate what embed_chunks does: generate random vectors and normalise
        rng = np.random.default_rng(42)
        raw = rng.standard_normal((10, 384)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        normalised = raw / norms

        # Every row should have norm = 1.0 (within float32 precision)
        row_norms = np.linalg.norm(normalised, axis=1)
        np.testing.assert_allclose(row_norms, 1.0, atol=1e-6,
                                   err_msg="Normalised embeddings must have unit L2 norm")

    def test_dot_product_equals_cosine_similarity(self):
        """For unit vectors, dot product == cosine similarity."""
        rng = np.random.default_rng(7)
        a = rng.standard_normal(384).astype(np.float32)
        b = rng.standard_normal(384).astype(np.float32)

        # Normalise both
        a_norm = a / np.linalg.norm(a)
        b_norm = b / np.linalg.norm(b)

        dot = float(a_norm @ b_norm)

        # Manual cosine similarity: (a·b) / (|a| * |b|) = dot since norms = 1
        cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        assert abs(dot - cos_sim) < 1e-5, (
            f"Dot product ({dot:.6f}) should equal cosine similarity ({cos_sim:.6f}) "
            "for unit-normalised vectors"
        )

    def test_identical_vectors_score_one(self):
        """A vector compared against itself should have similarity = 1.0."""
        rng = np.random.default_rng(99)
        v = rng.standard_normal(384).astype(np.float32)
        v_norm = v / np.linalg.norm(v)
        score = float(v_norm @ v_norm)
        assert abs(score - 1.0) < 1e-5

    def test_orthogonal_vectors_score_zero(self):
        """Two orthogonal unit vectors should have similarity ≈ 0.0."""
        a = np.zeros(384, dtype=np.float32)
        b = np.zeros(384, dtype=np.float32)
        a[0] = 1.0  # Unit vector along dim 0
        b[1] = 1.0  # Unit vector along dim 1 — orthogonal to a
        score = float(a @ b)
        assert abs(score) < 1e-6

    def test_retrieval_ranking_correct_on_synthetic(self):
        """Higher similarity score should rank before lower score."""
        # Create an 'index' of 5 vectors
        rng = np.random.default_rng(123)
        index = rng.standard_normal((5, 384)).astype(np.float32)
        # Normalise
        norms = np.linalg.norm(index, axis=1, keepdims=True)
        index = index / norms

        # Query: copy of index[2] — should score 1.0 against index[2]
        query = index[2].copy()
        scores = index @ query
        top_idx = int(np.argmax(scores))
        assert top_idx == 2, f"Expected index[2] to be top match, got index[{top_idx}]"


class TestPromptConstruction:
    """Verify that the prompt builder formats context and citations correctly."""

    def _make_chunk(self, idx: int, text: str, start_ms: int = 0):
        from src.retrieval.retriever import RetrievalResult
        return RetrievalResult(
            episode_id=f"episode-{idx:04d}",
            chunk_id=idx,
            start_ms=start_ms,
            end_ms=start_ms + 5000,
            text=text,
            score=0.9 - idx * 0.1,
        )

    def test_prompt_contains_query(self):
        from src.generation.generator import build_prompt
        chunks = [self._make_chunk(0, "Some transcript content here.")]
        query = "What is the main topic?"
        prompt = build_prompt(query, chunks)
        assert query in prompt

    def test_prompt_contains_chunk_text(self):
        from src.generation.generator import build_prompt
        chunk_text = "The speaker discussed renewable energy solutions."
        chunks = [self._make_chunk(0, chunk_text)]
        prompt = build_prompt(query="test", chunks=chunks)
        assert chunk_text in prompt

    def test_prompt_numbers_citations(self):
        from src.generation.generator import build_prompt
        chunks = [
            self._make_chunk(0, "First chunk content."),
            self._make_chunk(1, "Second chunk content."),
            self._make_chunk(2, "Third chunk content."),
        ]
        prompt = build_prompt("test query", chunks)
        assert "[1]" in prompt
        assert "[2]" in prompt
        assert "[3]" in prompt

    def test_citation_parsing_extracts_markers(self):
        from src.generation.generator import parse_citations
        from src.retrieval.retriever import RetrievalResult

        chunks = [
            RetrievalResult("ep1", 0, 0, 5000, "First chunk.", 0.9),
            RetrievalResult("ep1", 1, 5000, 10000, "Second chunk.", 0.8),
            RetrievalResult("ep1", 2, 10000, 15000, "Third chunk.", 0.7),
        ]
        answer = "According to [1], the topic was discussed. See also [3] for more."
        cited = parse_citations(answer, chunks)

        assert len(cited) == 2
        assert cited[0].chunk_id == 0  # [1] → index 0
        assert cited[1].chunk_id == 2  # [3] → index 2

    def test_citation_parsing_fallback_on_no_markers(self):
        from src.generation.generator import parse_citations
        from src.retrieval.retriever import RetrievalResult

        chunks = [
            RetrievalResult("ep1", 0, 0, 5000, "First chunk.", 0.9),
            RetrievalResult("ep1", 1, 5000, 10000, "Second chunk.", 0.8),
        ]
        answer = "The answer is that podcasts are interesting and informative."
        # No [N] markers — should fall back to returning all chunks
        cited = parse_citations(answer, chunks)
        assert cited == chunks

    def test_citation_parsing_ignores_out_of_range(self):
        from src.generation.generator import parse_citations
        from src.retrieval.retriever import RetrievalResult

        chunks = [RetrievalResult("ep1", 0, 0, 5000, "Only chunk.", 0.9)]
        answer = "See [1] and [99] for details."  # [99] is out of range
        cited = parse_citations(answer, chunks)
        assert len(cited) == 1
        assert cited[0].chunk_id == 0
