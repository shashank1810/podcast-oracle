"""
Config loader for Podcast Oracle.

What this module does:
    Reads config.yaml from the project root, validates every field using
    Pydantic v2 models, and returns a single typed `AppConfig` object.
    Any misconfiguration (wrong type, missing field) raises a clear error
    at startup — not buried inside a downstream function call.

Why Pydantic for config?
    Raw YAML gives you a plain dict — no type safety, no validation, no
    IDE autocomplete. Pydantic converts that dict into a Python dataclass
    with guaranteed types and helpful error messages if something is wrong.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Sub-models (one per config section) ──────────────────────────────────────

class PathsConfig(BaseModel):
    """File-system paths, all relative to the project root."""

    raw_audio: str = "data/raw_audio"
    transcripts: str = "data/transcripts"
    vector_store: str = "data/vector_store"
    logs: str = "logs/app.log"


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: str = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"


class TranscriptionConfig(BaseModel):
    """faster-whisper transcription settings."""

    # Allow fields starting with 'model_' — Pydantic reserves this prefix
    # by default but we legitimately need it for model_size.
    model_config = ConfigDict(protected_namespaces=())

    model_size: Literal["tiny", "base", "small", "medium", "large-v2", "large-v3"] = "base"
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    compute_type: Literal["int8", "float16", "float32"] = "int8"
    word_timestamps: bool = True
    no_speech_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    target_sample_rate: int = Field(default=16000, ge=8000, le=48000)

    @field_validator("no_speech_threshold")
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        """Ensure threshold is a sensible probability value."""
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"no_speech_threshold must be 0.0–1.0, got {v}")
        return v


class ChunkingConfig(BaseModel):
    """Text chunking settings (Phase 2)."""

    target_tokens: int = Field(default=200, ge=50, le=1000)
    max_tokens: int = Field(default=300, ge=50, le=2000)
    overlap_fraction: float = Field(default=0.20, ge=0.0, le=0.5)
    min_chunk_chars: int = Field(default=50, ge=10)

    @field_validator("max_tokens")
    @classmethod
    def max_gte_target(cls, v: int, info) -> int:
        """max_tokens must be >= target_tokens."""
        target = info.data.get("target_tokens", 0)
        if v < target:
            raise ValueError(f"max_tokens ({v}) must be >= target_tokens ({target})")
        return v


class EmbeddingsConfig(BaseModel):
    """Sentence-transformer embedding settings (Phase 3)."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = Field(default=384, ge=1)
    batch_size: int = Field(default=64, ge=1)


class RetrievalConfig(BaseModel):
    """Vector search retrieval settings (Phase 3+)."""

    top_k: int = Field(default=5, ge=1, le=50)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)


class GenerationConfig(BaseModel):
    """Ollama LLM generation settings (Phase 4)."""

    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    request_timeout: int = Field(default=120, ge=10)
    max_tokens: int = Field(default=1024, ge=64)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class ProjectConfig(BaseModel):
    """Top-level project metadata."""

    name: str = "Podcast Oracle"
    version: str = "0.1.0"


class AppConfig(BaseModel):
    """
    Root configuration object.

    All sub-configs are nested here. Use `get_config()` to get a cached
    singleton — do not instantiate this class directly in application code.
    """

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    def resolve_path(self, relative: str) -> Path:
        """
        Resolve a config path relative to the project root.

        The project root is detected by walking up from this file until
        config.yaml is found — so the code works regardless of where
        the user runs commands from.

        Args:
            relative: A path string from config (e.g. "data/raw_audio").

        Returns:
            Absolute Path object.
        """
        root = _find_project_root()
        return root / relative


# ── Project root detection ────────────────────────────────────────────────────

def _find_project_root() -> Path:
    """
    Walk upward from this file until we find config.yaml.

    This makes imports work regardless of the current working directory,
    which is important for both CLI usage and pytest invocations.

    Returns:
        Path to the project root directory.

    Raises:
        FileNotFoundError: If config.yaml cannot be found in any ancestor.
    """
    current = Path(__file__).resolve()
    for parent in [current, *current.parents]:
        if (parent / "config.yaml").exists():
            return parent
    raise FileNotFoundError(
        "config.yaml not found in any ancestor directory. "
        "Are you running from inside the podcast-oracle/ project? "
        f"Started search from: {current}"
    )


# ── Public API ────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """
    Load and validate config.yaml, returning a cached AppConfig.

    Uses `lru_cache` so the file is only read once per process — every
    module that calls `get_config()` gets the same object.

    Returns:
        Validated AppConfig instance.

    Raises:
        FileNotFoundError: If config.yaml is missing.
        yaml.YAMLError: If config.yaml has invalid YAML syntax.
        pydantic.ValidationError: If config values fail type/range checks.
    """
    root = _find_project_root()
    config_path = root / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        raw: dict = yaml.safe_load(f) or {}

    # Allow environment variables to override config values at runtime.
    # Example: PODCAST_ORACLE_GENERATION__OLLAMA_MODEL=mistral
    # (We do this manually rather than via pydantic-settings to keep
    # the YAML as the primary source of truth.)
    _apply_env_overrides(raw)

    return AppConfig(**raw)


def _apply_env_overrides(raw: dict) -> None:
    """
    Apply environment variable overrides to the raw config dict (in-place).

    Naming convention: PODCAST_ORACLE_<SECTION>__<KEY>=value
    Example: PODCAST_ORACLE_GENERATION__OLLAMA_MODEL=mistral

    Args:
        raw: The parsed YAML dict, mutated in-place.
    """
    prefix = "PODCAST_ORACLE_"
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        # Strip prefix and split on double-underscore to get section + field
        path = key[len(prefix):].lower().split("__", 1)
        if len(path) == 2:
            section, field = path
            if section in raw and isinstance(raw[section], dict):
                raw[section][field] = value
