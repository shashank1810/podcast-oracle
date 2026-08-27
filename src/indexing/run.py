"""
CLI entry point for Phase 3 indexing: transcript → embeddings → vector store.

Usage:
    # Index a specific transcript by episode ID
    python -m src.indexing.run --episode-id <uuid>

    # Index all transcripts in data/transcripts/
    python -m src.indexing.run --all

    # Re-index (remove old vectors first)
    python -m src.indexing.run --all --force
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging


def _setup() -> None:
    config = get_config()
    log_file = config.resolve_path(config.paths.logs)
    setup_logging(level=config.logging.level, fmt=config.logging.format, log_file=str(log_file))


def _index_transcript(json_path: Path) -> bool:
    """
    Load a transcript JSON, chunk it, and index the chunks.

    Args:
        json_path: Path to a transcript JSON file.

    Returns:
        True on success, False on recoverable failure.
    """
    from src.ingestion.models import Transcript
    from src.indexing.chunker import chunk_transcript
    from src.indexing.embedder import index_episode

    logger = get_logger(__name__)

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        transcript = Transcript(**data)
    except Exception as exc:
        logger.error("Failed to load transcript %s: %s", json_path.name, exc)
        return False

    try:
        chunks = chunk_transcript(transcript)
        if not chunks:
            logger.warning("No chunks produced for %s — skipping", json_path.name)
            return True  # Not an error, just an empty transcript

        index_episode(chunks)
        logger.info(
            "✓ Indexed: %s [%d chunks, episode_id=%s]",
            json_path.name, len(chunks), transcript.episode_id[:8]
        )
        return True
    except Exception as exc:
        logger.exception("Failed to index %s: %s", json_path.name, exc)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.indexing.run",
        description="Chunk transcripts and build/update the vector store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Index all transcripts
  python -m src.indexing.run --all

  # Index one specific transcript
  python -m src.indexing.run --episode-id abc123de-...

  # Re-index everything (removes old vectors first)
  python -m src.indexing.run --all --force
        """,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--all", action="store_true", help="Index all transcripts")
    source.add_argument("--episode-id", type=str, help="UUID of a specific episode to index")

    args = parser.parse_args()
    _setup()
    logger = get_logger(__name__)
    config = get_config()

    transcripts_dir = config.resolve_path(config.paths.transcripts)

    if args.all:
        json_files = sorted(transcripts_dir.glob("*.json"))
        if not json_files:
            logger.warning("No transcript JSONs found in %s", transcripts_dir)
            sys.exit(0)
        logger.info("Indexing %d transcript(s)", len(json_files))
    else:
        # Find transcript by episode ID prefix match
        matches = [
            p for p in transcripts_dir.glob("*.json")
            if p.stem.startswith(args.episode_id)
        ]
        if not matches:
            logger.error(
                "No transcript found for episode-id prefix '%s' in %s",
                args.episode_id, transcripts_dir
            )
            sys.exit(1)
        json_files = matches

    successes, failures = 0, 0
    for path in json_files:
        if _index_transcript(path):
            successes += 1
        else:
            failures += 1

    logger.info("Done: %d succeeded, %d failed", successes, failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
