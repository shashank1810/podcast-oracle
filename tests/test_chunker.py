"""
Tests for the chunker (Phase 2).

Run with:
    pytest tests/test_chunker.py -v

What we test:
    - Short segment merging
    - Overlap between consecutive chunks
    - Run-on sentences that exceed max_tokens
    - One-word "yeah/right" segments don't become solo chunks
    - chunk start_ms < end_ms (ordering sanity)
    - chunk_id is sequential
"""

from __future__ import annotations

import pytest

from src.ingestion.models import Transcript, TranscriptSegment, WordTimestamp
from src.indexing.chunker import chunk_transcript, _merge_short_segments


# ── Factories ─────────────────────────────────────────────────────────────────

def _make_word(word: str, start_ms: int, end_ms: int) -> WordTimestamp:
    return WordTimestamp(word=word, start_ms=start_ms, end_ms=end_ms)


def _make_segment(
    segment_id: int,
    text: str,
    start_ms: int,
    end_ms: int,
    words: list[WordTimestamp] | None = None,
) -> TranscriptSegment:
    if words is None:
        # Auto-generate evenly spaced word timestamps
        tokens = text.split()
        span = end_ms - start_ms
        step = span // max(len(tokens), 1)
        words = [
            _make_word(t, start_ms + i * step, start_ms + (i + 1) * step)
            for i, t in enumerate(tokens)
        ]
    return TranscriptSegment(
        segment_id=segment_id,
        start_ms=start_ms,
        end_ms=end_ms,
        text=text,
        words=words,
        speaker=None,
        no_speech_prob=0.0,
    )


def _make_transcript(segments: list[TranscriptSegment]) -> Transcript:
    return Transcript(
        episode_id="test-episode-uuid-0001",
        source_file="test.mp3",
        source_hash="abc123",
        language="en",
        duration_seconds=segments[-1].end_ms / 1000 if segments else 0,
        segments=segments,
        model_size="base",
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestMergeShortSegments:
    """Unit tests for the short-segment merging helper."""

    def test_short_segment_merges_into_previous(self):
        """A one-word segment should be merged into the preceding segment."""
        segs = [
            _make_segment(0, "This is a normal sentence with enough words.", 0, 4000),
            _make_segment(1, "Yeah.", 4000, 4500),  # Very short
        ]
        result = _merge_short_segments(segs, min_chars=20)
        assert len(result) == 1
        assert "Yeah." in result[0].text

    def test_short_segment_at_start_is_kept(self):
        """If the first segment is short and there's no predecessor, keep it."""
        segs = [
            _make_segment(0, "Yeah.", 0, 500),
            _make_segment(1, "This is a normal sentence with enough words.", 500, 4500),
        ]
        result = _merge_short_segments(segs, min_chars=20)
        # First segment has nothing to merge into, so it stays
        assert len(result) == 2

    def test_merged_end_ms_updated(self):
        """After merging, end_ms should reflect the end of the absorbed segment."""
        segs = [
            _make_segment(0, "Long enough segment text here.", 0, 3000),
            _make_segment(1, "Yep.", 3000, 3400),
        ]
        result = _merge_short_segments(segs, min_chars=20)
        assert result[0].end_ms == 3400

    def test_normal_segments_unchanged(self):
        """Segments above min_chars threshold should not be modified."""
        segs = [
            _make_segment(0, "First segment with enough content to stand alone.", 0, 4000),
            _make_segment(1, "Second segment also with enough content.", 4000, 8000),
        ]
        result = _merge_short_segments(segs, min_chars=20)
        assert len(result) == 2


class TestChunkTranscript:
    """Integration tests for the full chunking pipeline."""

    def test_basic_chunking_produces_chunks(self):
        """A normal transcript should produce at least one chunk."""
        segments = [
            _make_segment(
                i,
                f"This is sentence number {i} of the test transcript with enough words to matter.",
                i * 5000,
                (i + 1) * 5000,
            )
            for i in range(10)
        ]
        transcript = _make_transcript(segments)
        chunks = chunk_transcript(transcript)
        assert len(chunks) >= 1

    def test_chunk_ids_are_sequential(self):
        """chunk_id values should be 0, 1, 2, … without gaps."""
        segments = [
            _make_segment(i, f"Sentence {i} is here and contains enough words to pass.", i * 3000, (i + 1) * 3000)
            for i in range(15)
        ]
        transcript = _make_transcript(segments)
        chunks = chunk_transcript(transcript)
        ids = [c.chunk_id for c in chunks]
        assert ids == list(range(len(chunks)))

    def test_chunk_timestamps_ordered(self):
        """Each chunk's start_ms should be less than or equal to end_ms."""
        segments = [
            _make_segment(i, f"Sentence {i} contains enough words to matter greatly.", i * 4000, (i + 1) * 4000)
            for i in range(12)
        ]
        transcript = _make_transcript(segments)
        chunks = chunk_transcript(transcript)
        for chunk in chunks:
            assert chunk.start_ms <= chunk.end_ms, (
                f"chunk_id={chunk.chunk_id}: start_ms={chunk.start_ms} > end_ms={chunk.end_ms}"
            )

    def test_overlap_produces_content_repetition(self):
        """With overlap > 0, consecutive chunks should share some content."""
        # Build a transcript with many distinct sentences
        sentences = [
            f"The speaker discussed topic {i} in considerable detail during this part of the episode."
            for i in range(30)
        ]
        segments = [
            _make_segment(i, s, i * 3000, (i + 1) * 3000)
            for i, s in enumerate(sentences)
        ]
        transcript = _make_transcript(segments)
        chunks = chunk_transcript(transcript)

        if len(chunks) < 2:
            pytest.skip("Not enough chunks to test overlap")

        # Check that at least one pair of consecutive chunks shares text
        found_overlap = False
        for i in range(len(chunks) - 1):
            words_a = set(chunks[i].text.lower().split())
            words_b = set(chunks[i + 1].text.lower().split())
            if words_a & words_b:  # Non-empty intersection
                found_overlap = True
                break
        assert found_overlap, "Expected at least one pair of overlapping consecutive chunks"

    def test_empty_transcript_returns_empty(self):
        """An empty transcript should return an empty list without error."""
        transcript = _make_transcript([])
        chunks = chunk_transcript(transcript)
        assert chunks == []

    def test_episode_id_propagated(self):
        """All chunks should carry the source episode_id."""
        segments = [
            _make_segment(i, f"Sentence {i} has enough content to be useful in retrieval.", i * 3000, (i + 1) * 3000)
            for i in range(8)
        ]
        transcript = _make_transcript(segments)
        chunks = chunk_transcript(transcript)
        for chunk in chunks:
            assert chunk.episode_id == transcript.episode_id

    def test_long_runon_sentence_handled(self):
        """A sentence exceeding max_tokens should not be silently dropped."""
        # Create a very long sentence (many repeated words)
        long_text = " ".join(["word"] * 500)  # ~500 tokens
        segments = [
            _make_segment(0, long_text, 0, 30000),
        ]
        transcript = _make_transcript(segments)
        # Should not raise, and should produce at least one chunk
        chunks = chunk_transcript(transcript)
        assert len(chunks) >= 1

    def test_chunk_text_nonempty(self):
        """No chunk should have empty or whitespace-only text."""
        segments = [
            _make_segment(i, f"Real content sentence {i} for testing chunk text validity.", i * 2000, (i + 1) * 2000)
            for i in range(10)
        ]
        transcript = _make_transcript(segments)
        chunks = chunk_transcript(transcript)
        for chunk in chunks:
            assert chunk.text.strip(), f"chunk_id={chunk.chunk_id} has empty text"


class TestChunkTokenCounts:
    """Verify that token counts are within configured limits."""

    def test_token_counts_within_max(self):
        """No chunk should exceed max_tokens by more than one sentence worth."""
        from src.utils.config import get_config
        config = get_config()
        max_tokens = config.chunking.max_tokens

        segments = [
            _make_segment(i, f"Sentence {i} about the podcast episode topic and discussion.", i * 3000, (i + 1) * 3000)
            for i in range(20)
        ]
        transcript = _make_transcript(segments)
        chunks = chunk_transcript(transcript)

        for chunk in chunks:
            # Allow some slack (one sentence overshoot is acceptable)
            assert chunk.token_count <= max_tokens * 1.5, (
                f"chunk_id={chunk.chunk_id} has {chunk.token_count} tokens, "
                f"max is {max_tokens}"
            )
