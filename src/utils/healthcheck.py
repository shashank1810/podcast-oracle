"""
Dependency health check for Podcast Oracle.

What this module does:
    Verifies that every external dependency is installed and reachable
    before any real work begins. Think of it as a pre-flight checklist.

    Run with:
        python -m src.utils.healthcheck

    Output: a coloured status table — green ✓ for OK, red ✗ for failure —
    plus clear, actionable instructions for anything that's missing.

Why run this first?
    Without this, a broken dependency surfaces as a cryptic Python
    ImportError or a subprocess crash buried in a long traceback — often
    after minutes of work have already been done. This module fails fast,
    at the very start, with a human-readable explanation of the fix.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable

import requests

# We bootstrap the logger here without loading the full config, because
# config loading itself depends on PyYAML which may not be installed yet.
# We use a simple print-based approach for the healthcheck output itself,
# and only initialise the file logger if the check passes.

# ANSI colours (same as logger.py — duplicated here to avoid circular imports)
_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_BOLD = "\033[1m"
_RESET = "\033[0m"

_TICK = f"{_GREEN}✓{_RESET}"
_CROSS = f"{_RED}✗{_RESET}"
_WARN = f"{_YELLOW}⚠{_RESET}"


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class CheckResult:
    """
    Result of a single dependency check.

    Attributes:
        name:    Human-readable name of the dependency.
        ok:      True if the dependency is available and working.
        detail:  Version string or additional info on success.
        fix:     Actionable fix instructions on failure.
    """

    name: str
    ok: bool
    detail: str = ""
    fix: str = ""


# ── Individual checks ─────────────────────────────────────────────────────────

def check_python_version() -> CheckResult:
    """
    Verify that Python 3.11+ is being used.

    faster-whisper and some typing features require 3.11+. Running on an
    older version would cause cryptic SyntaxErrors later.
    """
    version = sys.version_info
    ok = version >= (3, 11)
    detail = f"Python {version.major}.{version.minor}.{version.micro}"
    fix = (
        "Python 3.11 or newer is required.\n"
        "  Ubuntu/Debian: sudo apt install python3.11\n"
        "  Or use pyenv:  https://github.com/pyenv/pyenv"
    )
    return CheckResult(name="Python ≥ 3.11", ok=ok, detail=detail, fix=fix)


def check_ffmpeg() -> CheckResult:
    """
    Verify that ffmpeg is installed and on the system PATH.

    ffmpeg is used to normalise audio to 16kHz mono WAV before Whisper
    ingestion. Without it, transcription quality will silently degrade.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        return CheckResult(
            name="ffmpeg",
            ok=False,
            fix=(
                "ffmpeg is not installed or not on PATH.\n"
                "  Ubuntu/Debian: sudo apt install ffmpeg\n"
                "  macOS (Homebrew): brew install ffmpeg\n"
                "  Windows (Chocolatey): choco install ffmpeg\n"
                "  Then open a new terminal so PATH is refreshed."
            ),
        )

    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # ffmpeg -version exits 0 and writes to stdout
        first_line = result.stdout.splitlines()[0] if result.stdout else "unknown version"
        return CheckResult(name="ffmpeg", ok=True, detail=first_line)
    except subprocess.TimeoutExpired:
        return CheckResult(
            name="ffmpeg",
            ok=False,
            fix="ffmpeg was found but timed out. This is unusual — try running `ffmpeg -version` manually.",
        )
    except Exception as exc:
        return CheckResult(
            name="ffmpeg",
            ok=False,
            fix=f"ffmpeg check failed unexpectedly: {exc}",
        )


def check_ollama() -> CheckResult:
    """
    Verify that Ollama is running and llama3.2 is pulled.

    Ollama is a local server (like a local OpenAI API) that runs LLMs
    on your machine. It must be running before generation can work.
    This check pings its /api/tags endpoint.
    """
    base_url = "http://localhost:11434"

    # Step 1: Is the Ollama server process running?
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        return CheckResult(
            name="Ollama (server)",
            ok=False,
            fix=(
                "Ollama server is not running.\n"
                "  1. Install Ollama: https://ollama.ai/download\n"
                "  2. Start it:       ollama serve\n"
                "  3. Pull model:     ollama pull llama3.2\n"
                "  Then re-run this healthcheck."
            ),
        )
    except requests.exceptions.Timeout:
        return CheckResult(
            name="Ollama (server)",
            ok=False,
            fix="Ollama server timed out — it may be starting up. Wait 10s and retry.",
        )
    except requests.exceptions.HTTPError as exc:
        return CheckResult(
            name="Ollama (server)",
            ok=False,
            fix=f"Ollama returned HTTP error: {exc}",
        )

    # Step 2: Is llama3.2 pulled?
    try:
        tags_data = response.json()
        models = tags_data.get("models", [])
        model_names = [m.get("name", "") for m in models]
        # Model names are like "llama3.2:latest" — check for the base name
        llama_found = any("llama3.2" in name for name in model_names)
    except Exception:
        llama_found = False

    if not llama_found:
        available = ", ".join(model_names) if model_names else "none"
        return CheckResult(
            name="Ollama (llama3.2 model)",
            ok=False,
            detail=f"Available models: {available}",
            fix=(
                "The llama3.2 model is not pulled yet.\n"
                "  Run: ollama pull llama3.2\n"
                "  This downloads ~2GB — do it once and it's cached locally.\n"
                f"  Currently available: {available}"
            ),
        )

    return CheckResult(
        name="Ollama (server + llama3.2)",
        ok=True,
        detail=f"Server running at {base_url}, llama3.2 found",
    )


def check_python_package(package: str, import_name: str | None = None) -> CheckResult:
    """
    Check if a Python package can be imported.

    Args:
        package:     Display name (e.g. "faster-whisper").
        import_name: Actual import name if different (e.g. "faster_whisper").
                     Defaults to `package` with hyphens replaced by underscores.

    Returns:
        CheckResult with version info on success.
    """
    if import_name is None:
        import_name = package.replace("-", "_")

    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "installed (version unknown)")
        return CheckResult(name=f"Python: {package}", ok=True, detail=f"v{version}")
    except ImportError as exc:
        return CheckResult(
            name=f"Python: {package}",
            ok=False,
            fix=(
                f"Package '{package}' is not installed.\n"
                f"  Run: pip install -r requirements.txt\n"
                f"  Import error: {exc}"
            ),
        )


# ── Runner ────────────────────────────────────────────────────────────────────

def run_all_checks() -> list[CheckResult]:
    """
    Run all dependency checks and return results.

    Returns:
        List of CheckResult objects, one per dependency.
    """
    results: list[CheckResult] = []

    # System-level checks
    results.append(check_python_version())
    results.append(check_ffmpeg())
    results.append(check_ollama())

    # Python package checks — (display_name, import_name or None)
    packages = [
        ("pydantic", None),
        ("yaml", "yaml"),                            # PyYAML
        ("faster-whisper", "faster_whisper"),
        ("sentence-transformers", "sentence_transformers"),
        ("numpy", None),
        ("torch", None),
        ("streamlit", None),
        ("pytest", None),
        ("tiktoken", None),
        ("rich", None),
        ("requests", None),
        ("ollama", None),
    ]
    for display, import_name in packages:
        results.append(check_python_package(display, import_name))

    return results


def print_report(results: list[CheckResult]) -> bool:
    """
    Print a formatted status table and return True if all checks passed.

    Args:
        results: List of CheckResult objects.

    Returns:
        True if every check passed, False if any failed.
    """
    print()
    print(f"{_BOLD}{'─' * 60}{_RESET}")
    print(f"{_BOLD}  🎙  Podcast Oracle — Dependency Health Check{_RESET}")
    print(f"{_BOLD}{'─' * 60}{_RESET}")
    print()

    all_ok = True
    failures: list[CheckResult] = []

    for result in results:
        icon = _TICK if result.ok else _CROSS
        status = "OK" if result.ok else "FAIL"
        detail = f"  {result.detail}" if result.detail else ""
        colour = _GREEN if result.ok else _RED
        print(f"  {icon}  {colour}{status:<6}{_RESET}  {result.name}{detail}")
        if not result.ok:
            all_ok = False
            failures.append(result)

    print()
    print(f"{_BOLD}{'─' * 60}{_RESET}")

    if all_ok:
        print(f"\n  {_GREEN}{_BOLD}All checks passed. Podcast Oracle is ready.{_RESET}\n")
    else:
        print(f"\n  {_RED}{_BOLD}{len(failures)} check(s) failed.{_RESET}\n")
        print("  Fix the issues below and re-run this healthcheck:\n")
        for failure in failures:
            print(f"  {_BOLD}► {failure.name}{_RESET}")
            # Indent each line of the fix instructions
            for line in failure.fix.splitlines():
                print(f"    {line}")
            print()

    return all_ok


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    """
    Main entry point: run checks, print report, exit with appropriate code.

    Exit code 0 = all checks passed.
    Exit code 1 = one or more checks failed.
    """
    results = run_all_checks()
    all_ok = print_report(results)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
