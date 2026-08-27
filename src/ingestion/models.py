"""
Pydantic data models for transcript output (Phase 1).

What this module does:
    Defines the shape of every transcript JSON file produced by the
    ingestion pipeline. Using Pydantic models means:
    - The JSON schema is documented in code, not in a README that gets stale.
    - Loading a JSON back from disk validates it automatically — corrupt or
      truncated files raise clear errors rather than mysterious KeyErrors later.

Schema design decisions:
    - Timestamps stored in milliseconds (int), not seconds (float).
      Reason: floats have rounding errors. 1200ms is exact; 1.2000000001s
      is a subtle bug waiting to happen when you seek an audio player.
    - `speaker` field present but nullable from the start, so diarization
      (speaker identification) can be added in a future phase without
      requiring a JSON migration.
    - `words` list on each segment preserves word-level timing for accurate
      chunk boundary timestamps in Phase 2.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class WordTimestamp(BaseModel):
    """
    Timing information for a single transcribed word.

    Attributes:
        word:     The transcribed word text (may include punctuation).
        start_ms: When this word starts, in milliseconds from audio start.
        end_ms:   When this word ends, in milliseconds from audio start.
    """

    word: str
    start_ms: int = Field(ge=0, description="Word start time in milliseconds")
    end_ms: int = Field(ge=0, description="Word end time in milliseconds")


class TranscriptSegment(BaseModel):
    """
    A single continuous speech segment from the transcript.

    Whisper divides audio into segments — roughly, one clause or sentence.
    Each segment has its own text and word-level timestamps.

    Attributes:
        segment_id:      Sequential index (0, 1, 2, …) within the episode.
        start_ms:        Segment start time in milliseconds.
        end_ms:          Segment end time in milliseconds.
        text:            Full transcribed text of this segment.
        words:           Per-word timestamps within this segment.
        speaker:         Speaker label — null in v1 (diarization not yet implemented).
        no_speech_prob:  Whisper's confidence that this segment is silence/noise.
                         Higher = more likely to be a false transcription.
                         Segments above config.transcription.no_speech_threshold
                         are filtered out during ingestion.
    """

    segment_id: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)
    speaker: Optional[str] = None  # Placeholder for Phase 6 diarization
    no_speech_prob: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Whisper's probability that this segment contains no speech",
    )


class Transcript(BaseModel):
    """
    Complete transcript for one audio episode.

    This is the top-level object serialised to disk as a JSON file at:
        data/transcripts/<episode_id>.json

    Attributes:
        episode_id:       UUID that uniquely identifies this episode. Used as
                          the foreign key in all downstream data (chunks, vectors).
        source_file:      Basename of the original audio file (not the full path —
                          paths are machine-specific; basenames are portable).
        source_hash:      SHA-256 hex digest of the original file. Used for
                          idempotency: if this hash already exists in the
                          transcripts directory, skip re-transcription.
        language:         BCP-47 language code detected by Whisper (e.g. "en", "fr").
        duration_seconds: Total audio duration in seconds (float for sub-second accuracy).
        segments:         Ordered list of transcript segments.
        model_size:       Whisper model used (recorded for reproducibility auditing).
    """

    model_config = ConfigDict(protected_namespaces=())

    episode_id: str = Field(description="UUID v4 string")
    source_file: str = Field(description="Original audio filename (basename only)")
    source_hash: str = Field(description="SHA-256 hex digest of source audio file")
    language: str = Field(description="BCP-47 language code, e.g. 'en'")
    duration_seconds: float = Field(ge=0.0)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    model_size: str = Field(description="Whisper model size used for transcription")
