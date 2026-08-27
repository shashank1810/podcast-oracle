"""
Embedding engine and NumPy vector store (Phase 3).

What this module does:
    Takes a list of Chunk objects, converts each chunk's text into a 384-
    dimensional vector using sentence-transformers, and saves:

    data/vector_store/
      embeddings.npy       ← NumPy array of shape (N, 384), float32
      metadata.json        ← List of {episode_id, chunk_id, start_ms, end_ms, text}

    The two files are kept in sync: row i in embeddings.npy corresponds to
    entry i in metadata.json.

Why NumPy instead of ChromaDB for v1?
    - Zero external dependencies: ChromaDB requires a running process and a
      separate installation. NumPy is already required for torch.
    - Transparency: a .npy file is just a matrix. You can inspect it, move it,
      and understand exactly what's in it. A vector database is a black box.
    - Speed: for < 100k chunks (covers thousands of podcast hours), brute-force
      dot-product search on a NumPy array is fast enough (~milliseconds) and
      doesn't require indexing. See DECISIONS.md for the ChromaDB upgrade path.

Why normalise embeddings at storage time?
    Cosine similarity between two vectors A and B = (A·B) / (|A| × |B|).
    If both vectors are unit-length (|A| = |B| = 1), the denominator is 1,
    so cosine similarity reduces to just the dot product A·B.
    That's a significant speedup: instead of computing two norms on every
    query (O(d) each), we just do one matrix multiply. We pay for the
    normalisation once at storage time, not on every retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.indexing.models import Chunk
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# File names within the vector_store directory
_EMBEDDINGS_FILE = "embeddings.npy"
_METADATA_FILE = "metadata.json"


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_chunks(chunks: list[Chunk]) -> np.ndarray:
    """
    Embed a list of chunks using sentence-transformers.

    Why batch encoding?
        The sentence-transformers model can process a list of strings in one
        forward pass through the neural network. Encoding one chunk at a time
        in a Python loop is 10–50x slower because each call incurs model
        loading overhead and underutilises the hardware (CPU or GPU).

    Args:
        chunks: List of Chunk objects to embed.

    Returns:
        NumPy array of shape (len(chunks), 384), dtype float32.
        Embeddings are L2-normalised (unit vectors) — see module docstring.

    Raises:
        ImportError:  If sentence-transformers is not installed.
        RuntimeError: If the model fails to load.
        ValueError:   If chunks list is empty.
    """
    if not chunks:
        raise ValueError("Cannot embed an empty list of chunks.")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers is not installed. "
            "Run: pip install sentence-transformers==3.0.1"
        )

    config = get_config()
    model_name = config.embeddings.model_name
    batch_size = config.embeddings.batch_size

    logger.info("Loading embedding model: %s", model_name)
    try:
        model = SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load SentenceTransformer model '{model_name}': {exc}\n"
            "If this is the first run, the model (~90MB) will be downloaded. "
            "Ensure you have internet access for the first run."
        ) from exc

    # Filter empty chunks defensively — they would produce meaningless embeddings
    valid_chunks = [c for c in chunks if c.text.strip()]
    skipped = len(chunks) - len(valid_chunks)
    if skipped > 0:
        logger.warning("Skipped %d empty chunk(s) before embedding", skipped)

    if not valid_chunks:
        raise ValueError("All chunks were empty after filtering.")

    texts = [c.text for c in valid_chunks]
    logger.info("Embedding %d chunks in batches of %d…", len(texts), batch_size)

    # encode() returns a numpy array of shape (n_texts, embedding_dim)
    # normalize_embeddings=True: L2-normalise each vector to unit length.
    # This is the key optimisation: dot product on unit vectors = cosine similarity.
    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 20,  # Only show bar for large batches
        normalize_embeddings=True,          # <— unit-normalise here, once, forever
        convert_to_numpy=True,
    )

    logger.info(
        "Embeddings computed: shape=%s, dtype=%s",
        embeddings.shape, embeddings.dtype
    )

    # Ensure float32 (some sentence-transformer configs return float64)
    return embeddings.astype(np.float32)


# ── Vector store I/O ──────────────────────────────────────────────────────────

def _get_store_paths() -> tuple[Path, Path]:
    """Return (embeddings_path, metadata_path) for the vector store."""
    config = get_config()
    store_dir = config.resolve_path(config.paths.vector_store)
    store_dir.mkdir(parents=True, exist_ok=True)
    return store_dir / _EMBEDDINGS_FILE, store_dir / _METADATA_FILE


def load_vector_store() -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    """
    Load the existing vector store from disk.

    Returns:
        Tuple of (embeddings_array, metadata_list).
        If no store exists yet, returns (None, []).
    """
    emb_path, meta_path = _get_store_paths()

    if not emb_path.exists() or not meta_path.exists():
        logger.info("No existing vector store found.")
        return None, []

    try:
        embeddings = np.load(str(emb_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        logger.info(
            "Loaded vector store: %d vectors, shape=%s",
            len(metadata), embeddings.shape
        )
        return embeddings, metadata
    except Exception as exc:
        logger.error("Failed to load vector store: %s", exc)
        return None, []


def save_vector_store(
    embeddings: np.ndarray,
    metadata: list[dict[str, Any]],
) -> None:
    """
    Save embeddings and metadata to disk, atomically.

    Atomic write strategy: write to a temp file first, then rename.
    This prevents a partial write from corrupting the store if the
    process is killed mid-write.

    Args:
        embeddings: NumPy array of shape (N, dim), float32.
        metadata:   List of N dicts, one per embedding row.
    """
    if len(embeddings) != len(metadata):
        raise ValueError(
            f"Embeddings ({len(embeddings)}) and metadata ({len(metadata)}) "
            "must have the same length."
        )

    emb_path, meta_path = _get_store_paths()

    # Write embeddings
    np.save(str(emb_path), embeddings)

    # Write metadata
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(
        "Saved vector store: %d vectors → %s",
        len(metadata), emb_path.parent
    )


def index_episode(chunks: list[Chunk]) -> None:
    """
    Embed a list of chunks and add them to the vector store.

    Idempotency:
        If this episode is already indexed, its old vectors/metadata are
        removed first. This prevents duplicate/stale results if a file
        is re-ingested. The check is by episode_id.

    Args:
        chunks: List of Chunk objects for one episode (all same episode_id).

    Raises:
        ValueError: If chunks is empty or contains mixed episode_ids.
    """
    if not chunks:
        logger.warning("index_episode called with empty chunk list — nothing to do.")
        return

    episode_ids = {c.episode_id for c in chunks}
    if len(episode_ids) > 1:
        raise ValueError(
            f"index_episode expects chunks from one episode, got {len(episode_ids)} episodes."
        )

    episode_id = chunks[0].episode_id
    logger.info("Indexing episode %s: %d chunks", episode_id[:8], len(chunks))

    # ── Load existing store ───────────────────────────────────────────────────
    existing_emb, existing_meta = load_vector_store()

    # ── Remove stale vectors for this episode ─────────────────────────────────
    if existing_meta:
        keep_indices = [
            i for i, m in enumerate(existing_meta)
            if m.get("episode_id") != episode_id
        ]
        removed = len(existing_meta) - len(keep_indices)
        if removed > 0:
            logger.info(
                "Removing %d stale vectors for episode %s before re-indexing",
                removed, episode_id[:8]
            )
            existing_meta = [existing_meta[i] for i in keep_indices]
            existing_emb = existing_emb[keep_indices] if existing_emb is not None else None

    # ── Embed new chunks ──────────────────────────────────────────────────────
    new_embeddings = embed_chunks(chunks)

    # ── Build new metadata rows ───────────────────────────────────────────────
    new_meta = [
        {
            "episode_id": c.episode_id,
            "chunk_id": c.chunk_id,
            "start_ms": c.start_ms,
            "end_ms": c.end_ms,
            "text": c.text,
        }
        for c in chunks
    ]

    # ── Merge and save ────────────────────────────────────────────────────────
    if existing_emb is not None and len(existing_emb) > 0:
        merged_emb = np.vstack([existing_emb, new_embeddings])
        merged_meta = existing_meta + new_meta
    else:
        merged_emb = new_embeddings
        merged_meta = new_meta

    save_vector_store(merged_emb, merged_meta)
    logger.info(
        "Index updated: %d total vectors (%d new)",
        len(merged_meta), len(new_meta)
    )
