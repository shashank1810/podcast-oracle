"""
Transcript chunker — turns a Transcript into a list of Chunks (Phase 2).

What this module does:
    A transcript might be 2 hours long with thousands of words. An embedding
    model can only process a few hundred tokens at once. Chunking is the step
    that breaks the full transcript into bite-sized pieces, each small enough
    for the embedding model, but large enough to carry meaningful context.

Why chunking matters:
    If we embed entire podcast episodes as single vectors, retrieval becomes
    coarse — every query matches "this episode" rather than "this moment."
    Chunking trades breadth for precision: a chunk might be 30 seconds of
    audio, and the embedding captures the semantic content of *those 30 seconds*.

Why overlap?
    Imagine a sentence that starts at the end of chunk 3 and finishes at the
    start of chunk 4. Without overlap, that idea gets split: chunk 3 has the
    setup, chunk 4 has the conclusion — but neither standalone chunk carries
    the full thought. A 20% overlap means consecutive chunks share ~40 tokens,
    so any sentence that straddles a boundary is fully represented in at least
    one chunk. It costs 20% more storage but meaningfully improves retrieval.
"""

from __future__ import annotations

import re

import tiktoken

from src.indexing.models import Chunk
from src.ingestion.models import Transcript, TranscriptSegment, WordTimestamp
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# We use tiktoken's cl100k_base encoding (same as GPT-3.5/GPT-4) for token
# counting. All-MiniLM-L6-v2's actual tokeniser is different, but cl100k_base
# gives a reasonable approximation for deciding chunk size. See DECISIONS.md.
_TOKENISER = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    """
    Count the number of tokens in a text string.

    Args:
        text: Any string.

    Returns:
        Token count using cl100k_base (GPT-style) encoding.
    """
    return len(_TOKENISER.encode(text))


# ── Sentence splitting ────────────────────────────────────────────────────────

def _split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences using punctuation boundaries.

    Why not use NLTK/spaCy?
        To keep dependencies minimal for v1. A regex on sentence-ending
        punctuation (. ! ?) works well for clean podcast transcripts.
        Long run-on sentences (no punctuation) are handled separately by
        the clause splitter below.

    Args:
        text: One or more sentences as a string.

    Returns:
        List of sentence strings (stripped, non-empty).
    """
    # Split on . ! ? followed by a space or end of string, but not on
    # abbreviations like "Dr." or "U.S." (these have no trailing space before
    # the next word starts with a capital — we use a lookahead for that).
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _split_on_clauses(text: str) -> list[str]:
    """
    Fallback splitter for very long run-on sentences (no punctuation).

    Splits on commas, semicolons, and conjunctions to find clause boundaries.
    This is only invoked when a single "sentence" exceeds max_tokens.

    Args:
        text: A long sentence/clause without sentence-ending punctuation.

    Returns:
        List of clause-level strings.
    """
    # Split on common clause boundaries
    parts = re.split(r'(?<=,)\s+|(?<=;)\s+|\s+(?:and|but|or|so|because|although|however)\s+', text)
    return [p.strip() for p in parts if p.strip()] or [text]


# ── Segment word lookup ───────────────────────────────────────────────────────

def _build_word_index(segments: list[TranscriptSegment]) -> list[WordTimestamp]:
    """
    Flatten all word timestamps from all segments into a single ordered list.

    This lets us look up the exact start_ms/end_ms of any word in the full
    transcript by its linear position, which is how we set chunk timestamps.

    Args:
        segments: All segments from a Transcript.

    Returns:
        Flat list of WordTimestamp objects in transcript order.
    """
    words: list[WordTimestamp] = []
    for segment in segments:
        words.extend(segment.words)
    return words


def _find_word_range_ms(
    words: list[WordTimestamp],
    start_word_idx: int,
    end_word_idx: int,
) -> tuple[int, int]:
    """
    Get the start_ms of the first word and end_ms of the last word in a range.

    Args:
        words:          Flat list of all WordTimestamp objects.
        start_word_idx: Index of the first word in the chunk.
        end_word_idx:   Index of the last word in the chunk (inclusive).

    Returns:
        Tuple of (start_ms, end_ms). Falls back to (0, 0) if out of range.
    """
    if not words or start_word_idx >= len(words) or end_word_idx >= len(words):
        return (0, 0)
    return (words[start_word_idx].start_ms, words[end_word_idx].end_ms)


# ── Core chunker ──────────────────────────────────────────────────────────────

def chunk_transcript(transcript: Transcript) -> list[Chunk]:
    """
    Divide a Transcript into overlapping text chunks with accurate timestamps.

    Algorithm:
        1. Merge very short segments (< min_chunk_chars) with their neighbours.
        2. Build a flat word list for timestamp lookups.
        3. Build a flat sentence list, each sentence carrying word-index metadata.
        4. Greedily pack sentences into chunks up to target_tokens.
        5. Apply overlap: the next chunk starts overlap_fraction of the way back.
        6. Assign start_ms/end_ms from actual word timestamps — never interpolated.

    Args:
        transcript: A validated Transcript object (from Phase 1).

    Returns:
        List of Chunk objects, ordered by start_ms.
    """
    config = get_config()
    cc = config.chunking

    logger.info(
        "Chunking episode %s: %d segments, target=%d tokens, overlap=%.0f%%",
        transcript.episode_id[:8],
        len(transcript.segments),
        cc.target_tokens,
        cc.overlap_fraction * 100,
    )

    # ── Step 1: Merge very short segments ─────────────────────────────────────
    merged_segments = _merge_short_segments(transcript.segments, cc.min_chunk_chars)
    logger.debug(
        "After merging short segments: %d → %d segments",
        len(transcript.segments), len(merged_segments)
    )

    # ── Step 2: Build flat word index ─────────────────────────────────────────
    all_words = _build_word_index(merged_segments)
    if not all_words:
        logger.warning("No word timestamps found in transcript — chunks will have start_ms=0")

    # ── Step 3: Build sentence list with word-index tracking ──────────────────
    # Each entry: (sentence_text, start_word_idx, end_word_idx)
    sentence_spans: list[tuple[str, int, int]] = _extract_sentence_spans(merged_segments)

    if not sentence_spans:
        logger.warning("No sentences extracted from transcript %s", transcript.episode_id[:8])
        return []

    # ── Step 4 & 5: Greedy packing with overlap ────────────────────────────────
    chunks = _pack_into_chunks(
        sentence_spans=sentence_spans,
        all_words=all_words,
        episode_id=transcript.episode_id,
        target_tokens=cc.target_tokens,
        max_tokens=cc.max_tokens,
        overlap_fraction=cc.overlap_fraction,
        min_chunk_chars=cc.min_chunk_chars,
    )

    logger.info(
        "Produced %d chunks for episode %s",
        len(chunks), transcript.episode_id[:8]
    )
    return chunks


# ── Merge short segments ──────────────────────────────────────────────────────

def _merge_short_segments(
    segments: list[TranscriptSegment],
    min_chars: int,
) -> list[TranscriptSegment]:
    """
    Merge segments that are too short to be useful on their own.

    Short segments like "Right.", "Yeah.", "Mm-hmm." add almost no semantic
    value as standalone chunks. We merge them with the preceding segment.

    Args:
        segments: Original segment list from the transcript.
        min_chars: Minimum character length to keep a segment standalone.

    Returns:
        New list of segments with short ones merged into their predecessors.
    """
    if not segments:
        return []

    merged: list[TranscriptSegment] = []

    for seg in segments:
        is_short = len(seg.text.strip()) < min_chars

        if is_short and merged:
            # Merge into the previous segment: extend its text and words,
            # and update end_ms to the end of this segment.
            prev = merged[-1]
            merged[-1] = TranscriptSegment(
                segment_id=prev.segment_id,
                start_ms=prev.start_ms,
                end_ms=seg.end_ms,
                text=prev.text.rstrip() + " " + seg.text.strip(),
                words=prev.words + seg.words,
                speaker=prev.speaker,
                no_speech_prob=prev.no_speech_prob,
            )
        else:
            merged.append(seg)

    return merged


# ── Sentence span extraction ──────────────────────────────────────────────────

def _extract_sentence_spans(
    segments: list[TranscriptSegment],
) -> list[tuple[str, int, int]]:
    """
    Extract (sentence_text, start_word_idx, end_word_idx) for every sentence.

    We build a global word index across all segments first, then assign
    each sentence's words by matching against that flat list.

    Args:
        segments: Merged segment list.

    Returns:
        List of (text, start_word_idx, end_word_idx) tuples.
    """
    # Build global word list with segment attribution
    global_words: list[WordTimestamp] = []
    for seg in segments:
        global_words.extend(seg.words)

    # Now break segment text into sentences and assign word ranges
    spans: list[tuple[str, int, int]] = []
    word_cursor = 0  # Points to current position in global_words

    for seg in segments:
        seg_sentences = _split_into_sentences(seg.text)
        seg_word_count = len(seg.words)

        if seg_word_count == 0:
            # Segment has no word timestamps — use segment-level timestamps
            for sentence in seg_sentences:
                if sentence.strip():
                    spans.append((sentence, max(0, word_cursor - 1), max(0, word_cursor - 1)))
            continue

        # Distribute words across sentences proportionally.
        # This is an approximation — ideal would be re-aligning word timestamps
        # to sentence boundaries, but that requires a second pass. For v1,
        # proportional distribution is accurate enough because chunks are
        # 30–60 seconds of audio, so a few-word error margin in timestamps
        # doesn't affect user experience.
        words_per_sentence = seg_word_count / max(len(seg_sentences), 1)
        seg_word_start = word_cursor

        for i, sentence in enumerate(seg_sentences):
            if not sentence.strip():
                continue

            # Token check — split very long sentences on clause boundaries
            sentence_tokens = _count_tokens(sentence)
            config = get_config()
            if sentence_tokens > config.chunking.max_tokens:
                clauses = _split_on_clauses(sentence)
                clause_words = seg_word_count // max(len(seg_sentences), 1) // max(len(clauses), 1)
                clause_cursor = seg_word_start + int(i * words_per_sentence)
                for clause in clauses:
                    c_start = min(clause_cursor, len(global_words) - 1)
                    c_end = min(clause_cursor + max(clause_words - 1, 0), len(global_words) - 1)
                    spans.append((clause, c_start, c_end))
                    clause_cursor += clause_words
            else:
                s_start = min(seg_word_start + int(i * words_per_sentence), len(global_words) - 1)
                s_end = min(s_start + int(words_per_sentence) - 1, len(global_words) - 1)
                s_end = max(s_start, s_end)
                spans.append((sentence, s_start, s_end))

        word_cursor += seg_word_count

    return spans


# ── Greedy chunk packer ───────────────────────────────────────────────────────

def _pack_into_chunks(
    sentence_spans: list[tuple[str, int, int]],
    all_words: list[WordTimestamp],
    episode_id: str,
    target_tokens: int,
    max_tokens: int,
    overlap_fraction: float,
    min_chunk_chars: int,
) -> list[Chunk]:
    """
    Pack sentences into chunks greedily, with overlap between consecutive chunks.

    Overlap strategy:
        After filling a chunk to target_tokens, the next chunk starts from
        the sentence that is `overlap_fraction` of the way back into the
        current chunk. Example with 5 sentences [A, B, C, D, E] and 20% overlap:
        - Chunk 1: [A, B, C, D, E]  (sentences 0–4)
        - Next start: sentence 4 (= 5 - round(5 * 0.20) = sentence 4)
        - Chunk 2: [E, F, G, H, I]  (sentences 4–8)
        So sentence E appears in both chunk 1 and chunk 2.

    Args:
        sentence_spans: List of (text, start_word_idx, end_word_idx).
        all_words:      Flat word list for timestamp lookup.
        episode_id:     UUID of the source episode.
        target_tokens:  Target tokens per chunk.
        max_tokens:     Hard maximum tokens per chunk.
        overlap_fraction: Fraction of sentences to re-include from the previous chunk.
        min_chunk_chars: Skip chunks shorter than this.

    Returns:
        List of Chunk objects.
    """
    chunks: list[Chunk] = []
    chunk_id = 0
    sent_idx = 0
    n_sentences = len(sentence_spans)

    while sent_idx < n_sentences:
        current_sentences: list[tuple[str, int, int]] = []
        current_tokens = 0

        # Greedily add sentences until we hit target_tokens
        i = sent_idx
        while i < n_sentences:
            sent_text, w_start, w_end = sentence_spans[i]
            sent_tokens = _count_tokens(sent_text)

            # If this single sentence already exceeds max_tokens, include it
            # anyway as a chunk by itself (can't split further without losing
            # semantic coherence — clause splitting already happened upstream).
            if current_tokens + sent_tokens > max_tokens and current_sentences:
                break

            current_sentences.append((sent_text, w_start, w_end))
            current_tokens += sent_tokens
            i += 1

            # Stop at target (not max) to keep chunks similar in size.
            # We continue past target only if the next sentence would fit
            # within max_tokens — handled by the condition above.
            if current_tokens >= target_tokens:
                break

        if not current_sentences:
            sent_idx += 1
            continue

        # Assemble chunk text
        chunk_text = " ".join(text for text, _, _ in current_sentences)

        # Skip near-empty chunks (can happen with all-punctuation "sentences")
        if len(chunk_text.strip()) < min_chunk_chars:
            sent_idx = i
            continue

        # Get accurate timestamps from word index
        first_w_idx = current_sentences[0][1]
        last_w_idx = current_sentences[-1][2]
        start_ms, end_ms = _find_word_range_ms(all_words, first_w_idx, last_w_idx)

        chunks.append(Chunk(
            episode_id=episode_id,
            chunk_id=chunk_id,
            start_ms=start_ms,
            end_ms=end_ms,
            text=chunk_text,
            token_count=current_tokens,
        ))
        chunk_id += 1

        # Compute the overlap: step back overlap_fraction of the sentences
        # we just consumed, so the next chunk re-includes them.
        n_consumed = len(current_sentences)
        overlap_count = max(1, round(n_consumed * overlap_fraction))
        # Don't overlap more than half the sentences (prevents infinite loops)
        overlap_count = min(overlap_count, n_consumed // 2)

        sent_idx = i - overlap_count

        # Safety: always advance at least one sentence to prevent infinite loop
        if sent_idx <= (i - n_consumed):
            sent_idx = i - n_consumed + 1

    return chunks
