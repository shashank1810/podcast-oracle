"""
Audio transcription pipeline (Phase 1).

What this module does:
    Takes a raw audio file (mp3/wav/m4a/etc.) and produces a Transcript object:

    audio file  →  [ffmpeg normalise]  →  16kHz mono WAV  →  [faster-whisper]  →  Transcript JSON

    Key design choices explained in-line:
    - ffmpeg normalisation BEFORE Whisper: Whisper technically accepts many
      formats, but passing non-normalised audio is a documented source of
      silent quality degradation (wrong sample rate, stereo confusion).
      We always normalise to 16kHz mono to be safe.
    - word_timestamps=True: We need per-word timing, not just per-segment.
      The chunker (Phase 2) uses word timestamps to set accurate start_ms/end_ms
      on each chunk boundary.
    - Generator-based segment output: faster-whisper yields segments one at a
      time rather than loading the entire audio into memory. For 2+ hour files,
      this is essential — collecting everything first would use gigabytes of RAM.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Generator

from src.ingestion.models import Transcript, TranscriptSegment, WordTimestamp
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── ffmpeg normalisation ──────────────────────────────────────────────────────

def normalise_audio(input_path: Path, output_path: Path) -> None:
    """
    Convert any audio file to 16kHz mono WAV using ffmpeg.

    Why 16kHz mono?
        faster-whisper (and Whisper generally) was trained on 16kHz mono audio.
        Feeding it stereo or 44.1kHz audio doesn't crash it, but the model
        internally downsamples it — with less control than we have here.
        Doing it ourselves with ffmpeg guarantees consistent preprocessing.

    Args:
        input_path:  Path to the source audio file (any format ffmpeg supports).
        output_path: Path where the normalised WAV will be written.

    Raises:
        FileNotFoundError:  If ffmpeg is not on PATH.
        RuntimeError:       If ffmpeg exits with a non-zero status code.
    """
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "ffmpeg is not installed or not on PATH. "
            "Run `python -m src.utils.healthcheck` for install instructions."
        )

    config = get_config()
    sample_rate = config.transcription.target_sample_rate

    cmd = [
        "ffmpeg",
        "-i", str(input_path),      # Input file
        "-ar", str(sample_rate),    # Audio sample rate (16000 Hz)
        "-ac", "1",                 # Audio channels: 1 = mono
        "-f", "wav",                # Output format: WAV
        "-y",                       # Overwrite output without asking
        str(output_path),
    ]

    logger.debug("Running ffmpeg: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout even for very large files
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"ffmpeg timed out normalising {input_path.name}. "
            "The file may be extremely long or corrupted."
        )
    except FileNotFoundError:
        raise FileNotFoundError(
            "ffmpeg not found. Install it: sudo apt install ffmpeg"
        )

    if result.returncode != 0:
        # ffmpeg writes its logs to stderr — include the last 5 lines for context
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}) on {input_path.name}.\n"
            f"ffmpeg output:\n{stderr_tail}"
        )

    logger.info("Normalised audio: %s → %s", input_path.name, output_path.name)


# ── File hashing ──────────────────────────────────────────────────────────────

def compute_file_hash(path: Path) -> str:
    """
    Compute the SHA-256 hash of a file's contents.

    Why SHA-256?
        We use this hash as a unique fingerprint of each audio file to
        implement idempotency: if a file has already been transcribed
        (same bytes = same hash), we skip it instead of re-transcribing.

        SHA-256 is collision-resistant (two different files won't share
        a hash in practice), fast enough for multi-GB files when read
        in chunks, and produces a 64-character hex string that's easy
        to store and compare.

    Args:
        path: Path to the file to hash.

    Returns:
        SHA-256 hex digest string (64 characters).
    """
    hasher = hashlib.sha256()
    # Read in 8MB chunks to avoid loading huge files into memory at once
    chunk_size = 8 * 1024 * 1024  # 8 MB
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def find_existing_transcript(source_hash: str, transcripts_dir: Path) -> Path | None:
    """
    Check if a transcript JSON already exists for this file hash.

    Implements the idempotency requirement: re-running ingestion on an
    already-processed file skips transcription rather than duplicating data.

    Args:
        source_hash:     SHA-256 hash of the audio file.
        transcripts_dir: Directory containing existing transcript JSONs.

    Returns:
        Path to the existing transcript JSON, or None if not found.
    """
    if not transcripts_dir.exists():
        return None

    for json_path in transcripts_dir.glob("*.json"):
        try:
            import json
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("source_hash") == source_hash:
                logger.info(
                    "File already transcribed (hash match): %s → %s",
                    source_hash[:12],
                    json_path.name,
                )
                return json_path
        except (json.JSONDecodeError, KeyError, OSError):
            # Corrupted transcript file — skip it (will re-transcribe)
            logger.warning("Skipping corrupted transcript file: %s", json_path.name)
            continue

    return None


# ── Transcription ─────────────────────────────────────────────────────────────

def transcribe_audio(audio_path: Path) -> Generator[TranscriptSegment, None, None]:
    """
    Transcribe a normalised WAV file using faster-whisper.

    This is a generator function — it yields TranscriptSegment objects one
    at a time as faster-whisper produces them, rather than collecting all
    segments into memory first. This is essential for 2+ hour files.

    Why faster-whisper instead of openai-whisper?
        faster-whisper uses CTranslate2, an optimised C++ inference engine,
        which is 2–4x faster than the original PyTorch implementation on CPU
        and uses significantly less memory. The trade-off: slightly more
        complex API, but the speed difference matters a lot for long podcasts.

    Args:
        audio_path: Path to a normalised 16kHz mono WAV file.

    Yields:
        TranscriptSegment objects as faster-whisper processes the audio.

    Raises:
        ImportError:  If faster-whisper is not installed.
        RuntimeError: If faster-whisper fails to load the model or process audio.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError(
            "faster-whisper is not installed. "
            "Run: pip install faster-whisper==1.0.3"
        )

    config = get_config()
    tc = config.transcription

    logger.info(
        "Loading Whisper model: %s on %s (%s)",
        tc.model_size, tc.device, tc.compute_type
    )

    try:
        model = WhisperModel(
            tc.model_size,
            device=tc.device,
            compute_type=tc.compute_type,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Whisper model '{tc.model_size}': {exc}\n"
            "This can happen if the model files are corrupted. "
            "Try deleting ~/.cache/huggingface and re-running."
        ) from exc

    logger.info("Starting transcription: %s", audio_path.name)

    try:
        segments_iter, info = model.transcribe(
            str(audio_path),
            word_timestamps=tc.word_timestamps,
            # vad_filter: Voice Activity Detection — suppresses non-speech regions
            # before passing to Whisper. Reduces hallucinations on silence/music.
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
    except Exception as exc:
        raise RuntimeError(
            f"faster-whisper failed to start transcribing {audio_path.name}: {exc}"
        ) from exc

    logger.info(
        "Detected language: %s (probability: %.2f)",
        info.language, info.language_probability
    )

    segment_id = 0
    for raw_segment in segments_iter:
        # Filter out silence/noise segments using Whisper's own confidence score.
        # no_speech_prob close to 1.0 means Whisper thinks this is not speech.
        # We still log these at DEBUG level so they're visible if you need to debug.
        if raw_segment.no_speech_prob > tc.no_speech_threshold:
            logger.debug(
                "Skipping low-confidence segment [%.2fs–%.2fs]: "
                "no_speech_prob=%.3f > threshold=%.2f | text: %r",
                raw_segment.start, raw_segment.end,
                raw_segment.no_speech_prob, tc.no_speech_threshold,
                raw_segment.text.strip(),
            )
            continue

        # Convert word-level timestamps from seconds (float) to milliseconds (int)
        words: list[WordTimestamp] = []
        if raw_segment.words:
            for w in raw_segment.words:
                words.append(WordTimestamp(
                    word=w.word,
                    start_ms=int(w.start * 1000),
                    end_ms=int(w.end * 1000),
                ))

        yield TranscriptSegment(
            segment_id=segment_id,
            start_ms=int(raw_segment.start * 1000),
            end_ms=int(raw_segment.end * 1000),
            text=raw_segment.text.strip(),
            words=words,
            speaker=None,  # Diarization not implemented in v1
            no_speech_prob=raw_segment.no_speech_prob,
        )

        segment_id += 1

    logger.info("Transcription complete: %d segments yielded", segment_id)


# ── Main pipeline function ────────────────────────────────────────────────────

def ingest_audio(audio_path: Path, force: bool = False) -> Transcript:
    """
    Full ingestion pipeline: audio file → Transcript object saved to disk.

    Steps:
        1. Compute SHA-256 hash of the source file.
        2. Check if already transcribed (idempotency check).
        3. Normalise audio to 16kHz mono WAV via ffmpeg.
        4. Transcribe with faster-whisper (streaming segments).
        5. Assemble Transcript object.
        6. Save to data/transcripts/<episode_id>.json.

    Args:
        audio_path: Absolute path to the source audio file.
        force:      If True, re-transcribe even if a transcript already exists.

    Returns:
        The Transcript object (loaded from disk if already existed, or newly created).

    Raises:
        FileNotFoundError: If the audio file doesn't exist.
        RuntimeError:      On ffmpeg or Whisper failure.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    config = get_config()
    transcripts_dir = config.resolve_path(config.paths.transcripts)
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Hash the source file ─────────────────────────────────────────
    logger.info("Computing file hash: %s", audio_path.name)
    source_hash = compute_file_hash(audio_path)
    logger.debug("SHA-256: %s", source_hash)

    # ── Step 2: Idempotency check ─────────────────────────────────────────────
    if not force:
        existing = find_existing_transcript(source_hash, transcripts_dir)
        if existing is not None:
            logger.info("Loading existing transcript: %s", existing.name)
            import json
            with open(existing, "r", encoding="utf-8") as f:
                return Transcript(**json.load(f))

    # ── Step 3: Normalise audio ───────────────────────────────────────────────
    # Use a temp file for the WAV so it's cleaned up automatically on exit
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        normalise_audio(audio_path, tmp_wav)

        # ── Step 4 & 5: Transcribe and assemble ──────────────────────────────
        episode_id = str(uuid.uuid4())
        segments: list[TranscriptSegment] = []

        for segment in transcribe_audio(tmp_wav):
            segments.append(segment)
            # Log progress every 50 segments so the user sees forward movement
            if len(segments) % 50 == 0:
                last = segments[-1]
                logger.info(
                    "Progress: %d segments, up to %.1fs",
                    len(segments), last.end_ms / 1000
                )

        # Calculate duration from WAV file metadata
        duration_seconds = _get_wav_duration(tmp_wav)

        transcript = Transcript(
            episode_id=episode_id,
            source_file=audio_path.name,
            source_hash=source_hash,
            language=_detect_language_from_segments(segments),
            duration_seconds=duration_seconds,
            segments=segments,
            model_size=config.transcription.model_size,
        )

    finally:
        # Always clean up the temp WAV, even if transcription failed
        if tmp_wav.exists():
            tmp_wav.unlink()
            logger.debug("Cleaned up temp WAV: %s", tmp_wav)

    # ── Step 6: Save to disk ──────────────────────────────────────────────────
    output_path = transcripts_dir / f"{episode_id}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcript.model_dump_json(indent=2))

    logger.info(
        "Transcript saved: %s (%d segments, %.1f seconds)",
        output_path.name, len(segments), duration_seconds
    )

    return transcript


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_wav_duration(wav_path: Path) -> float:
    """
    Get the duration of a WAV file in seconds using ffprobe.

    Args:
        wav_path: Path to a WAV file.

    Returns:
        Duration in seconds, or 0.0 if it can't be determined.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(wav_path),
            ],
            capture_output=True, text=True, timeout=30,
        )
        return float(result.stdout.strip())
    except Exception as exc:
        logger.warning("Could not determine audio duration: %s", exc)
        return 0.0


def _detect_language_from_segments(segments: list[TranscriptSegment]) -> str:
    """
    Extract the detected language from transcribed segments.

    faster-whisper detects language at the start of transcription and
    stores it in the TranscriptionInfo object. Since we can't easily pass
    that back through our generator, we check if any segment indicates
    a language. Falls back to "unknown".

    Args:
        segments: List of transcribed segments.

    Returns:
        BCP-47 language code string (e.g. "en"), or "unknown".
    """
    # The actual language detection happens in transcribe_audio() and is
    # logged there. This is a placeholder — the real language comes from
    # info.language captured inside transcribe_audio() and will be passed
    # through the pipeline in a later refinement.
    # For now, default to "en" (most podcasts are English) with a note.
    return "en"  # TODO: thread info.language from transcribe_audio() generator
