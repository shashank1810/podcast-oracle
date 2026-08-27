"""
pytest configuration and shared fixtures for Podcast Oracle tests.

This file is automatically loaded by pytest before any test module runs.
Fixtures defined here are available to all tests without import.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work
# when pytest is run from any directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
