"""
Structured logging setup for Podcast Oracle.

What this module does:
    Configures Python's built-in `logging` module to:
    1. Print human-readable, coloured messages to the terminal (console handler).
    2. Write the same messages to a rotating log file in logs/app.log (file handler).

Why not just use `print()`?
    - `logging` gives you timestamps, severity levels, and the module name
      for free — essential for debugging long-running jobs.
    - Log files persist across runs, so you can review what happened during
      a 2-hour transcription job even after the terminal is closed.
    - Severity levels (DEBUG/INFO/WARNING/ERROR/CRITICAL) let you filter
      noise: normally you'd view INFO+, but if something breaks you can
      switch to DEBUG and see every step.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ANSI colour codes for terminal output.
# These make it immediately obvious when something is WARNING (yellow) or ERROR (red).
_COLOURS = {
    "DEBUG": "\033[36m",       # Cyan
    "INFO": "\033[32m",        # Green
    "WARNING": "\033[33m",     # Yellow
    "ERROR": "\033[31m",       # Red
    "CRITICAL": "\033[35m",    # Magenta
    "RESET": "\033[0m",
}


class _ColourFormatter(logging.Formatter):
    """
    A log formatter that prepends ANSI colour codes to the level name.

    Only applied to the console (stdout) handler — the file handler uses
    plain text so log files are readable in editors without ANSI noise.
    """

    def format(self, record: logging.LogRecord) -> str:
        colour = _COLOURS.get(record.levelname, _COLOURS["RESET"])
        reset = _COLOURS["RESET"]
        # Temporarily recolour the levelname in-place for this record.
        original_levelname = record.levelname
        record.levelname = f"{colour}{record.levelname:<8}{reset}"
        formatted = super().format(record)
        record.levelname = original_levelname  # Restore — record objects are reused
        return formatted


@lru_cache(maxsize=1)
def setup_logging(
    level: str = "INFO",
    fmt: str = "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    log_file: str | None = None,
) -> None:
    """
    Configure the root logger once for the entire process.

    Using `lru_cache` ensures this is only called once even if multiple
    modules import and call it — subsequent calls return immediately.

    Args:
        level:    Log level string (DEBUG/INFO/WARNING/ERROR/CRITICAL).
        fmt:      Log format string using Python's % style.
        log_file: Absolute path to the log file. If None, file logging
                  is disabled (useful for tests).
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Avoid adding duplicate handlers if this is somehow called twice
    # (e.g., during pytest reloads). The lru_cache prevents this in
    # normal usage, but this is a belt-and-suspenders guard.
    if root_logger.handlers:
        return

    # ── Console handler (coloured) ────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(_ColourFormatter(fmt=fmt, datefmt="%H:%M:%S"))
    root_logger.addHandler(console_handler)

    # ── File handler (plain text, rotating) ──────────────────────────────
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # RotatingFileHandler: keeps the log file from growing forever.
        # maxBytes=5MB, backupCount=3 → keeps up to 15MB of history.
        file_handler = RotatingFileHandler(
            filename=log_path,
            maxBytes=5 * 1024 * 1024,  # 5 MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(logging.Formatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S"))
        root_logger.addHandler(file_handler)

    # Suppress overly verbose third-party loggers that would otherwise
    # flood the output (e.g., sentence-transformers downloads its model
    # and logs every HTTP chunk; transformers logs deprecation warnings
    # on every import).
    _silence_noisy_libraries()


def _silence_noisy_libraries() -> None:
    """Set third-party library loggers to WARNING to reduce noise."""
    noisy = [
        "transformers",
        "sentence_transformers",
        "huggingface_hub",
        "urllib3",
        "filelock",
        "fsspec",
        "httpx",
    ]
    for name in noisy:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger for a specific module.

    Usage (at the top of any module):
        from src.utils.logger import get_logger
        logger = get_logger(__name__)

    Using `__name__` makes log lines show the exact module they came from,
    which is invaluable when debugging a multi-module pipeline.

    Args:
        name: Typically `__name__` of the calling module.

    Returns:
        A configured Logger instance.
    """
    return logging.getLogger(name)
