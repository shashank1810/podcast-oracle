"""
CLI Q&A loop for Phase 4: ask a question, get a cited answer.

Usage:
    # Single question
    python -m src.generation.ask "What did they say about climate change?"

    # Interactive REPL mode
    python -m src.generation.ask --interactive

    # Adjust retrieval sensitivity
    python -m src.generation.ask "your question" --top-k 8 --threshold 0.25
"""

from __future__ import annotations

import argparse
import sys

from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging

# ANSI colours for CLI output
_BOLD = "\033[1m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RESET = "\033[0m"


def _setup() -> None:
    config = get_config()
    log_file = config.resolve_path(config.paths.logs)
    setup_logging(level=config.logging.level, fmt=config.logging.format, log_file=str(log_file))


def _format_timestamp(ms: int) -> str:
    """Convert milliseconds to HH:MM:SS or MM:SS string."""
    total_sec = ms // 1000
    hours, remainder = divmod(total_sec, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _run_query(query: str, top_k: int, threshold: float) -> None:
    """
    Run a single query end-to-end and print the result.

    Args:
        query:     The user's question.
        top_k:     Number of chunks to retrieve.
        threshold: Minimum similarity score.
    """
    from src.retrieval.retriever import retrieve
    from src.generation.generator import generate_answer

    logger = get_logger(__name__)

    print(f"\n{_BOLD}{_CYAN}Query:{_RESET} {query}\n")
    print("─" * 60)

    # ── Retrieval ──────────────────────────────────────────────────────────────
    try:
        chunks = retrieve(query, top_k=top_k, similarity_threshold=threshold)
    except RuntimeError as exc:
        print(f"\n{_YELLOW}⚠  {exc}{_RESET}\n")
        return

    if not chunks:
        print(f"\n{_YELLOW}No relevant transcript segments found above threshold {threshold:.2f}.{_RESET}")
        print("Try lowering --threshold or indexing more content.\n")
        return

    # ── Generation ─────────────────────────────────────────────────────────────
    try:
        result = generate_answer(query, chunks)
    except ConnectionError as exc:
        print(f"\n{_YELLOW}⚠  Ollama not running: {exc}{_RESET}\n")
        # Still show retrieved chunks even if LLM fails
        _print_chunks(chunks)
        return
    except RuntimeError as exc:
        print(f"\n{_YELLOW}⚠  LLM error: {exc}{_RESET}\n")
        _print_chunks(chunks)
        return

    # ── Print answer ───────────────────────────────────────────────────────────
    print(f"\n{_BOLD}Answer:{_RESET}\n{result.answer}\n")

    # ── Print citations ────────────────────────────────────────────────────────
    print(f"{_BOLD}Sources:{_RESET}")
    sources = result.citations if result.citations else result.raw_chunks
    for i, chunk in enumerate(sources, start=1):
        start_ts = _format_timestamp(chunk.start_ms)
        end_ts = _format_timestamp(chunk.end_ms)
        print(
            f"  [{i}] {_GREEN}Episode:{_RESET} {chunk.episode_id[:8]}… "
            f"| {_GREEN}Time:{_RESET} {start_ts}–{end_ts} "
            f"| {_GREEN}Score:{_RESET} {chunk.score:.3f}"
        )
        # Print a snippet of the chunk text (first 120 chars)
        snippet = chunk.text[:120].replace("\n", " ")
        if len(chunk.text) > 120:
            snippet += "…"
        print(f"      \"{snippet}\"")
    print()


def _print_chunks(chunks) -> None:
    """Print raw retrieved chunks when LLM is unavailable."""
    print(f"\n{_BOLD}Retrieved Chunks (LLM unavailable):{_RESET}")
    for i, chunk in enumerate(chunks, start=1):
        ts = _format_timestamp(chunk.start_ms)
        print(f"  [{i}] {ts} — score {chunk.score:.3f}: {chunk.text[:100]}…")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.generation.ask",
        description="Ask a question against indexed podcast transcripts.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask. Omit to enter interactive mode.",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Start an interactive Q&A REPL.",
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Number of chunks to retrieve (default: from config).",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Minimum similarity threshold (default: from config).",
    )

    args = parser.parse_args()
    _setup()

    config = get_config()
    top_k = args.top_k or config.retrieval.top_k
    threshold = args.threshold if args.threshold is not None else config.retrieval.similarity_threshold

    if args.question:
        _run_query(args.question, top_k, threshold)
    elif args.interactive or not args.question:
        print(f"\n{_BOLD}🎙  Podcast Oracle — Interactive Q&A{_RESET}")
        print(f"Type your question and press Enter. Type 'quit' or Ctrl+C to exit.\n")
        while True:
            try:
                query = input(f"{_CYAN}Question:{_RESET} ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye.")
                break
            if not query:
                continue
            if query.lower() in {"quit", "exit", "q"}:
                print("Goodbye.")
                break
            _run_query(query, top_k, threshold)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
