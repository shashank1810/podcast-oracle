"""
Streamlit UI for Podcast Oracle (Phase 5).

Run with:
    streamlit run src/ui/app.py

What this UI does:
    1. Lets the user upload an audio file or pick one from data/raw_audio/.
    2. Runs the full ingestion + indexing pipeline with a progress bar.
    3. Provides a query box where the user types a question.
    4. Displays the LLM answer with numbered citations.
    5. Each citation has a button that seeks an HTML5 <audio> player to that moment.

Session state:
    Streamlit re-runs the entire script on every interaction. We use
    st.session_state to cache the loaded vector index so it isn't reloaded
    from disk on every rerender — only when new content is indexed.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import streamlit as st

# ── Page config must be the FIRST Streamlit call ─────────────────────────────
st.set_page_config(
    page_title="Podcast Oracle",
    page_icon="🎙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bootstrap path so src.* imports work when running via `streamlit run src/ui/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.config import get_config
from src.utils.logger import get_logger, setup_logging

config = get_config()
log_file = config.resolve_path(config.paths.logs)
setup_logging(level=config.logging.level, fmt=config.logging.format, log_file=str(log_file))
logger = get_logger(__name__)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .citation-card {
      background: #1e293b;
      border-left: 3px solid #6366f1;
      border-radius: 6px;
      padding: 12px 16px;
      margin: 8px 0;
      font-size: 0.9em;
  }
  .citation-meta {
      color: #94a3b8;
      font-size: 0.8em;
      margin-bottom: 6px;
  }
  .answer-box {
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 20px;
      margin: 16px 0;
  }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_ms(ms: int) -> str:
    """Format milliseconds as MM:SS or HH:MM:SS."""
    s = ms // 1000
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _list_raw_audio() -> list[Path]:
    """Return all audio files in data/raw_audio/."""
    audio_dir = config.resolve_path(config.paths.raw_audio)
    audio_dir.mkdir(parents=True, exist_ok=True)
    exts = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
    return sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in exts)


def _list_transcripts() -> list[dict]:
    """Return metadata for all indexed transcripts."""
    transcripts_dir = config.resolve_path(config.paths.transcripts)
    results = []
    if not transcripts_dir.exists():
        return results
    for jf in sorted(transcripts_dir.glob("*.json")):
        try:
            with open(jf) as f:
                d = json.load(f)
            results.append({
                "episode_id": d.get("episode_id", ""),
                "source_file": d.get("source_file", jf.name),
                "duration_seconds": d.get("duration_seconds", 0),
                "segments": len(d.get("segments", [])),
            })
        except Exception:
            pass
    return results


def _get_audio_path_for_episode(episode_id: str) -> Path | None:
    """Find the audio file for an episode by reading its transcript."""
    transcripts_dir = config.resolve_path(config.paths.transcripts)
    for jf in transcripts_dir.glob("*.json"):
        try:
            with open(jf) as f:
                d = json.load(f)
            if d.get("episode_id") == episode_id:
                source_file = d.get("source_file", "")
                audio_path = config.resolve_path(config.paths.raw_audio) / source_file
                if audio_path.exists():
                    return audio_path
        except Exception:
            pass
    return None


# ── Ingestion pipeline (runs in background thread) ────────────────────────────

def _run_ingestion_pipeline(audio_path: Path, status_container) -> bool:
    """
    Run ingestion + indexing for one audio file.

    This is called from a background thread to avoid blocking the Streamlit
    UI thread. We write status messages to a shared list that the main thread
    polls and displays.

    Args:
        audio_path:       Path to the audio file.
        status_container: A list used as a shared message queue.

    Returns:
        True on success.
    """
    try:
        from src.ingestion.transcriber import ingest_audio
        from src.indexing.chunker import chunk_transcript
        from src.indexing.embedder import index_episode

        status_container.append(("info", f"🔊 Normalising and transcribing {audio_path.name}…"))
        transcript = ingest_audio(audio_path)
        status_container.append(("info", f"✅ Transcription done: {len(transcript.segments)} segments"))

        status_container.append(("info", "✂️ Chunking transcript…"))
        chunks = chunk_transcript(transcript)
        status_container.append(("info", f"✅ Chunking done: {len(chunks)} chunks"))

        status_container.append(("info", "🔢 Computing embeddings and indexing…"))
        index_episode(chunks)
        status_container.append(("success", f"✅ Indexed {len(chunks)} chunks for {audio_path.name}"))

        # Invalidate the cached vector store so retrieval uses new data
        if "vector_store_loaded" in st.session_state:
            del st.session_state["vector_store_loaded"]

        return True

    except Exception as exc:
        status_container.append(("error", f"❌ Pipeline failed: {exc}"))
        logger.exception("Ingestion pipeline failed for %s", audio_path.name)
        return False


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _render_sidebar():
    with st.sidebar:
        st.title("🎙 Podcast Oracle")
        st.caption("Local-first semantic search for podcasts")
        st.divider()

        st.subheader("📂 Index Audio")

        # Tab: upload vs pick from folder
        tab_upload, tab_folder = st.tabs(["Upload File", "From data/raw_audio/"])

        with tab_upload:
            uploaded = st.file_uploader(
                "Drop an audio file here",
                type=["mp3", "wav", "m4a", "flac", "ogg", "opus"],
                key="file_uploader",
            )
            if uploaded:
                audio_dir = config.resolve_path(config.paths.raw_audio)
                audio_dir.mkdir(parents=True, exist_ok=True)
                dest = audio_dir / uploaded.name
                if not dest.exists():
                    with open(dest, "wb") as f:
                        f.write(uploaded.read())
                    st.success(f"Saved to {dest.name}")
                if st.button("▶ Ingest & Index", key="btn_ingest_upload"):
                    _trigger_ingestion(dest)

        with tab_folder:
            audio_files = _list_raw_audio()
            if not audio_files:
                st.info("No audio files in data/raw_audio/ yet.")
            else:
                selected = st.selectbox(
                    "Pick a file",
                    options=audio_files,
                    format_func=lambda p: p.name,
                    key="folder_pick",
                )
                if st.button("▶ Ingest & Index", key="btn_ingest_folder"):
                    _trigger_ingestion(selected)

        st.divider()

        # Show indexed episodes
        st.subheader("📚 Indexed Episodes")
        transcripts = _list_transcripts()
        if not transcripts:
            st.info("No episodes indexed yet.")
        else:
            for t in transcripts:
                dur = int(t["duration_seconds"])
                h, rem = divmod(dur, 3600)
                m, s = divmod(rem, 60)
                dur_str = f"{h}h {m}m" if h else f"{m}m {s}s"
                st.markdown(
                    f"**{t['source_file']}**  \n"
                    f"<span style='color:#94a3b8;font-size:0.8em'>"
                    f"{t['segments']} segments · {dur_str}</span>",
                    unsafe_allow_html=True,
                )

        st.divider()
        st.caption(f"Model: {config.generation.ollama_model} · "
                   f"Embeddings: all-MiniLM-L6-v2 · "
                   f"Top-k: {config.retrieval.top_k}")


def _trigger_ingestion(audio_path: Path):
    """Start the ingestion pipeline and show live status."""
    status_msgs: list[tuple[str, str]] = []
    placeholder = st.empty()

    def _run():
        _run_ingestion_pipeline(audio_path, status_msgs)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    # Poll until thread completes
    import time
    while thread.is_alive():
        if status_msgs:
            with placeholder.container():
                for level, msg in status_msgs:
                    if level == "error":
                        st.error(msg)
                    elif level == "success":
                        st.success(msg)
                    else:
                        st.info(msg)
        time.sleep(0.5)

    # Final display
    with placeholder.container():
        for level, msg in status_msgs:
            if level == "error":
                st.error(msg)
            elif level == "success":
                st.success(msg)
            else:
                st.info(msg)


# ── Main area ─────────────────────────────────────────────────────────────────

def _render_main():
    st.header("Ask a Question")

    query = st.text_input(
        "Your question",
        placeholder="What did they say about climate change?",
        key="query_input",
    )

    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        top_k = st.number_input("Top-k chunks", min_value=1, max_value=20,
                                value=config.retrieval.top_k, key="top_k")
    with col2:
        threshold = st.slider("Min similarity", 0.0, 1.0,
                              value=config.retrieval.similarity_threshold,
                              step=0.05, key="threshold")

    ask_clicked = st.button("🔍 Ask", type="primary", key="ask_btn")

    if ask_clicked and query.strip():
        _run_query(query.strip(), int(top_k), float(threshold))
    elif ask_clicked:
        st.warning("Please enter a question first.")

    # Restore last result from session state
    if "last_result" in st.session_state and not ask_clicked:
        _display_result(
            st.session_state["last_result"]["query"],
            st.session_state["last_result"]["result"],
            st.session_state["last_result"]["chunks"],
        )


def _run_query(query: str, top_k: int, threshold: float):
    from src.retrieval.retriever import retrieve
    from src.generation.generator import generate_answer

    with st.spinner("Retrieving relevant segments…"):
        try:
            chunks = retrieve(query, top_k=top_k, similarity_threshold=threshold)
        except RuntimeError as exc:
            st.error(f"Retrieval error: {exc}")
            return

    if not chunks:
        st.warning(
            f"No transcript segments found above similarity threshold {threshold:.2f}. "
            "Try lowering 'Min similarity' or indexing more content."
        )
        return

    with st.spinner(f"Asking {config.generation.ollama_model}…"):
        try:
            result = generate_answer(query, chunks)
        except ConnectionError as exc:
            st.error(f"Ollama not running: {exc}")
            # Still show retrieved chunks
            _display_chunks_only(chunks)
            return
        except RuntimeError as exc:
            st.error(f"LLM error: {exc}")
            _display_chunks_only(chunks)
            return

    # Cache in session state so rerender doesn't re-query
    st.session_state["last_result"] = {
        "query": query,
        "result": result,
        "chunks": chunks,
    }
    _display_result(query, result, chunks)


def _display_result(query: str, result, chunks):
    from src.generation.generator import GenerationResult

    st.subheader(f"Answer to: *{query}*")
    st.markdown(f"<div class='answer-box'>{result.answer}</div>",
                unsafe_allow_html=True)

    sources = result.citations if result.citations else result.raw_chunks
    st.subheader(f"Sources ({len(sources)})")

    for i, chunk in enumerate(sources, start=1):
        episode_audio = _get_audio_path_for_episode(chunk.episode_id)
        start_ts = _fmt_ms(chunk.start_ms)
        end_ts = _fmt_ms(chunk.end_ms)

        with st.expander(
            f"[{i}] {chunk.episode_id[:8]}… · {start_ts}–{end_ts} · score {chunk.score:.3f}",
            expanded=(i == 1),
        ):
            st.markdown(f"_{chunk.text}_")

            if episode_audio:
                # Render an HTML5 audio player that auto-seeks to start_ms
                start_sec = chunk.start_ms / 1000
                audio_bytes = episode_audio.read_bytes()

                # Unique key per chunk to avoid Streamlit widget conflicts
                player_key = f"audio_{chunk.episode_id[:8]}_{chunk.chunk_id}"
                st.audio(audio_bytes, format=f"audio/{episode_audio.suffix.lstrip('.')}", start_time=int(start_sec))
                st.caption(f"▶ Starts at {start_ts} in {episode_audio.name}")
            else:
                st.caption(f"(Audio file not found — original: episode {chunk.episode_id[:8]})")


def _display_chunks_only(chunks):
    st.subheader("Retrieved Chunks (LLM unavailable)")
    for i, chunk in enumerate(chunks, start=1):
        ts = _fmt_ms(chunk.start_ms)
        st.markdown(f"**[{i}]** `{ts}` score={chunk.score:.3f} — {chunk.text[:200]}…")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    _render_sidebar()
    _render_main()


main()
