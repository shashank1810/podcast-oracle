"""
CLI entry point for audio ingestion (Phase 1).

Usage:
    python -m src.ingestion.run --file data/raw_audio/test.mp3
    python -m src.ingestion.run --file data/raw_audio/test.mp3 --force
    python -m src.ingestion.run --dir data/raw_audio/  # process all files in folder

The --force flag re-transcribes even if the file was already processed.
Without it, duplicate ingestion is safely skipped (idempotent).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging

# We set up logging before anything else so early errors are captured.
# The actual log level and file path come from config once it's loaded.


def _setup() -> None:
    """Bootstrap logging using config values."""
    config = get_config()
    log_file = config.resolve_path(config.paths.logs)
    setup_logging(
        level=config.logging.level,
        fmt=config.logging.format,
        log_file=str(log_file),
    )


def _process_file(audio_path: Path, force: bool) -> bool:
    """
    Ingest a single audio file, returning True on success.

    Args:
        audio_path: Path to the audio file.
        force:      Re-transcribe even if already done.

    Returns:
        True on success, False on failure (error is logged, not re-raised,
        so batch processing can continue with other files).
    """
    from src.ingestion.transcriber import ingest_audio

    logger = get_logger(__name__)

    try:
        transcript = ingest_audio(audio_path, force=force)
        logger.info(
            "✓ Ingested: %s  [episode_id=%s, segments=%d, duration=%.1fs]",
            audio_path.name,
            transcript.episode_id,
            len(transcript.segments),
            transcript.duration_seconds,
        )
        return True
    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc)
        return False
    except RuntimeError as exc:
        logger.error(
            "Ingestion failed for %s: %s",
            audio_path.name, exc
        )
        return False
    except Exception as exc:
        # Catch-all for unexpected errors — log with full traceback
        logger.exception(
            "Unexpected error ingesting %s: %s",
            audio_path.name, exc
        )
        return False


def main() -> None:
    """Parse CLI arguments and run ingestion."""
    parser = argparse.ArgumentParser(
        prog="python -m src.ingestion.run",
        description="Ingest audio files and produce transcript JSONs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest a single file
  python -m src.ingestion.run --file data/raw_audio/episode1.mp3

  # Force re-transcription even if already done
  python -m src.ingestion.run --file data/raw_audio/episode1.mp3 --force

  # Ingest all audio files in a directory
  python -m src.ingestion.run --dir data/raw_audio/
        """,
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--file",
        type=Path,
        help="Path to a single audio file (mp3/wav/m4a/flac/etc.)",
    )
    source.add_argument(
        "--dir",
        type=Path,
        help="Directory containing audio files — all are ingested.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-transcribe even if this file was already processed.",
    )

    args = parser.parse_args()
    _setup()

    logger = get_logger(__name__)
    config = get_config()

    # Resolve relative paths against the project root
    if args.file:
        files = [config.resolve_path(str(args.file)) if not args.file.is_absolute() else args.file]
    else:
        dir_path = config.resolve_path(str(args.dir)) if not args.dir.is_absolute() else args.dir
        if not dir_path.is_dir():
            logger.error("Not a directory: %s", dir_path)
            sys.exit(1)

        # Collect all common audio formats
        audio_extensions = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}
        files = [
            p for p in sorted(dir_path.iterdir())
            if p.suffix.lower() in audio_extensions
        ]

        if not files:
            logger.warning("No audio files found in: %s", dir_path)
            sys.exit(0)

        logger.info("Found %d audio file(s) to process", len(files))

    # Process files — failures are logged but don't stop the batch
    successes = 0
    failures = 0

    for audio_path in files:
        logger.info("Processing: %s", audio_path.name)
        if _process_file(audio_path, args.force):
            successes += 1
        else:
            failures += 1

    # Summary
    logger.info("─" * 50)
    logger.info("Done: %d succeeded, %d failed", successes, failures)

    if failures > 0:
        sys.exit(1)  # Non-zero exit so CI/scripts can detect partial failure


if __name__ == "__main__":
    main()
