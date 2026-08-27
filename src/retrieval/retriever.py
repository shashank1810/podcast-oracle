"""
Vector retrieval — given a query, find the most relevant chunks (Phase 3).

What this module does:
    Takes a natural-language query string, embeds it with the same model
    used to embed the chunks, and does a brute-force dot-product search
    over the NumPy embedding matrix.

Why brute-force dot product?
    With normalised unit-vector embeddings, dot product = cosine similarity.
    For N < 100k chunks, a single matrix multiplication (query @ embeddings.T)
    runs in ~1–5ms on CPU — fast enough that approximate nearest-neighbour
    (ANN) indexing (like FAISS or ChromaDB's HNSW) adds complexity with no
    real benefit at this scale. See DECISIONS.md for the ChromaDB upgrade path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.indexing.embedder import load_vector_store
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    """
    A single retrieved chunk with its similarity score and metadata.

    Attributes:
        episode_id:  UUID of the source episode.
        chunk_id:    Sequential chunk index within the episode.
        start_ms:    Chunk start time in milliseconds (for audio seeking).
        end_ms:      Chunk end time in milliseconds.
        text:        The chunk text content.
        score:       Cosine similarity score (0.0–1.0). Higher = more relevant.
    """

    episode_id: str
    chunk_id: int
    start_ms: int
    end_ms: int
    text: str
    score: float


from functools import lru_cache


@lru_cache(maxsize=1)
def _get_model(model_name: str):
    """Load and cache the sentence-transformers model instance."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def _embed_query(query: str) -> np.ndarray:
    """
    Embed a query string into a normalised 384-dim vector.

    Uses the same model and normalisation as the stored chunk embeddings,
    which is critical: if the query and chunks are in different vector
    spaces, similarity scores will be meaningless.

    Args:
        query: Natural-language question or search string.

    Returns:
        1D NumPy array of shape (384,), float32, unit-normalised.
    """
    config = get_config()
    model = _get_model(config.embeddings.model_name)

    # encode() with normalize_embeddings=True returns a unit vector.
    # We get a (1, 384) array back; squeeze to (384,).
    vector: np.ndarray = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vector[0].astype(np.float32)


def retrieve(
    query: str,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
) -> list[RetrievalResult]:
    """
    Find the top-k most relevant chunks for a query.

    Algorithm:
        1. Embed the query → unit vector q of shape (384,)
        2. Compute scores = embeddings_matrix @ q  (shape: N,)
           Because all embeddings are unit-normalised, this equals cosine similarity.
        3. Sort descending, take top_k, filter by threshold.

    Args:
        query:               Natural-language question string.
        top_k:               Max chunks to return. Defaults to config value.
        similarity_threshold: Min score to include. Defaults to config value.

    Returns:
        List of RetrievalResult objects, sorted by score descending.
        Returns empty list if no chunks pass the threshold.

    Raises:
        RuntimeError: If the vector store is empty (no episodes indexed yet).
    """
    config = get_config()
    top_k = top_k if top_k is not None else config.retrieval.top_k
    threshold = similarity_threshold if similarity_threshold is not None else config.retrieval.similarity_threshold

    # ── Load vector store ──────────────────────────────────────────────────────
    embeddings, metadata = load_vector_store()

    if embeddings is None or len(metadata) == 0:
        raise RuntimeError(
            "Vector store is empty. Run ingestion and indexing first:\n"
            "  python -m src.ingestion.run --file data/raw_audio/episode.mp3\n"
            "  python -m src.indexing.run --episode-id <uuid>"
        )

    # ── Embed the query ────────────────────────────────────────────────────────
    logger.debug("Embedding query: %r", query[:80])
    query_vec = _embed_query(query)  # shape: (384,)

    # ── Compute cosine similarities in one matrix op ───────────────────────────
    # embeddings shape: (N, 384)
    # query_vec shape:  (384,)
    # scores shape:     (N,)  — each value is the dot product (= cosine sim)
    scores: np.ndarray = embeddings @ query_vec

    # ── Get top-k indices (descending) ────────────────────────────────────────
    # np.argsort returns ascending; [::-1] reverses to descending
    sorted_indices = np.argsort(scores)[::-1][:top_k]

    # ── Build results, applying threshold ─────────────────────────────────────
    results: list[RetrievalResult] = []
    for idx in sorted_indices:
        score = float(scores[idx])
        if score < threshold:
            logger.debug(
                "Chunk %d below threshold (%.3f < %.3f) — stopping early",
                idx, score, threshold
            )
            break  # Scores are sorted descending; once below threshold, rest are too

        meta: dict[str, Any] = metadata[idx]
        results.append(RetrievalResult(
            episode_id=meta["episode_id"],
            chunk_id=meta["chunk_id"],
            start_ms=meta["start_ms"],
            end_ms=meta["end_ms"],
            text=meta["text"],
            score=score,
        ))

    logger.info(
        "Retrieved %d chunk(s) for query %r (threshold=%.2f)",
        len(results), query[:50], threshold
    )

    if not results:
        logger.info(
            "No chunks above similarity threshold %.2f — "
            "consider lowering retrieval.similarity_threshold in config.yaml",
            threshold
        )

    return results
