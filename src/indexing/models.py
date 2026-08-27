"""
Pydantic data model for a text chunk (Phase 2).

A "chunk" is a window of transcript text, small enough for an embedding
model to process meaningfully (~150–300 tokens). Every chunk carries the
metadata needed to link it back to its source audio moment.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """
    A single text chunk derived from a transcript.

    Attributes:
        episode_id:  UUID of the source episode (links back to Transcript).
        chunk_id:    Sequential index within this episode (0, 1, 2, …).
        start_ms:    Timestamp of the *first word* in this chunk, in ms.
                     This is pulled from actual word-level timestamps —
                     NOT estimated or interpolated.
        end_ms:      Timestamp of the *last word* in this chunk, in ms.
        text:        The raw transcript text for this chunk.
        token_count: Approximate token count (tiktoken cl100k_base encoding).
                     Stored for debugging — lets you verify chunk sizes are
                     within the configured target range.
    """

    episode_id: str
    chunk_id: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    token_count: int = Field(ge=0)
