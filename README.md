# Podcast Oracle

A local-first Retrieval-Augmented Generation (RAG) system for semantic search over long-form audio — podcasts, lectures, interviews.

## What it does

1. **Ingests** an audio file → transcribes it with [faster-whisper](https://github.com/guillaumekln/faster-whisper)
2. **Chunks** the transcript into overlapping text windows
3. **Embeds** each chunk with `all-MiniLM-L6-v2` (384-dim sentence embeddings)
4. **Retrieves** the most relevant chunks for a natural-language question
5. **Generates** a cited answer using a local LLM (Ollama/llama3.2)
6. **Displays** the answer in a Streamlit UI with clickable timestamps that seek an `<audio>` player

Everything runs fully offline — no OpenAI, no cloud APIs.

---

## Architecture

```
audio file
    │
    ▼
[ffmpeg] → 16kHz mono WAV
    │
    ▼
[faster-whisper] → Transcript JSON  (data/transcripts/<uuid>.json)
    │                  word-level timestamps, SHA-256 hash, episode_id
    ▼
[Chunker] → Chunks  (~200 tokens, 20% overlap, sentence-boundary splits)
    │
    ▼
[SentenceTransformer] → 384-dim normalised embeddings
    │
    ├──→ data/vector_store/embeddings.npy   (NumPy float32 matrix)
    └──→ data/vector_store/metadata.json    (chunk metadata index)
                                │
               [User query] ───▼
                        embed query → dot-product search → top-k chunks
                                │
                        [Ollama/llama3.2] ← prompt with context + citations
                                │
                        Answer + [1],[2],… citations → Streamlit UI
                                │
                        <audio> player seeks to start_ms
```

---

## Why these design decisions?

### NumPy over ChromaDB (for v1)

For a few thousand chunks (covering hundreds of podcast hours), brute-force cosine search on a NumPy matrix runs in milliseconds — no indexing needed. ChromaDB adds a persistent server, a separate install step, and query latency overhead that only pays off at millions of vectors. NumPy is transparent: you can inspect the `.npy` file directly. ChromaDB is a TODO for v2.

### Embedding normalisation at storage time

Cosine similarity = `(A·B) / (|A|·|B|)`. If both vectors are unit-length, the denominator is always 1, so cosine similarity reduces to a plain dot product. We normalise once when saving embeddings, then every query is just `embeddings_matrix @ query_vector` — no per-query norm computation.

### 20% chunk overlap

A sentence that straddles two chunk boundaries loses its meaning when split. With 20% overlap, consecutive chunks share ~40 tokens of context. This costs 20% more storage but meaningfully improves retrieval recall at boundaries.

### Sentence-boundary chunking (not fixed word count)

Cutting mid-sentence produces fragments that embed poorly — the embedding model can't determine the full meaning of an incomplete thought. We split on punctuation boundaries first, then pack sentences greedily into the token window.

### faster-whisper over openai-whisper

faster-whisper uses CTranslate2 (a C++ inference engine), making it 2–4× faster than the original PyTorch Whisper on CPU with 4× less memory. For 1-hour podcasts on a laptop CPU, this is the difference between a 10-minute wait and a 40-minute wait.

### Word-level timestamps (not segment-level)

Whisper can produce segment-level timestamps (one timestamp per ~20-word clause). We request word-level timestamps instead and propagate them through to chunk boundaries. This means the "seek to this moment" button in the UI is accurate to within one word, not one clause.

---

## Setup

### Prerequisites

| Dependency | Install |
|---|---|
| Python 3.11+ | `sudo apt install python3.11` or [pyenv](https://github.com/pyenv/pyenv) |
| ffmpeg | `sudo apt install ffmpeg` |
| Ollama | [ollama.ai/download](https://ollama.ai/download) |
| llama3.2 model | `ollama pull llama3.2` (after installing Ollama) |

### Install

```bash
cd podcast-oracle/

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies (pinned versions for reproducibility)
pip install -r requirements.txt

# Verify everything is ready
python -m src.utils.healthcheck
```

---

## Usage

### Phase 0 — Healthcheck

```bash
python -m src.utils.healthcheck
```

Shows green ✓ / red ✗ per dependency with actionable fix instructions.

### Phase 1 — Ingest audio

```bash
# Single file
python -m src.ingestion.run --file data/raw_audio/episode1.mp3

# All files in folder
python -m src.ingestion.run --dir data/raw_audio/

# Force re-transcription (skip idempotency check)
python -m src.ingestion.run --file data/raw_audio/episode1.mp3 --force
```

Produces `data/transcripts/<uuid>.json` with word-level timestamps.

### Phase 2+3 — Index (chunk + embed)

```bash
# Index all transcripts
python -m src.indexing.run --all

# Index one episode
python -m src.indexing.run --episode-id <uuid-prefix>
```

Produces `data/vector_store/embeddings.npy` and `data/vector_store/metadata.json`.

### Phase 4 — Ask a question (CLI)

```bash
# Single question
python -m src.generation.ask "What did they say about remote work?"

# Interactive REPL
python -m src.generation.ask --interactive

# Adjust retrieval sensitivity
python -m src.generation.ask "your question" --top-k 8 --threshold 0.25
```

### Phase 5 — Streamlit UI

```bash
streamlit run src/ui/app.py
```

Opens in your browser at `http://localhost:8501`.

---

## Configuration

All tunable parameters live in `config.yaml` — no magic numbers in code.

Key settings:

| Setting | Default | Notes |
|---|---|---|
| `transcription.model_size` | `base` | `tiny`→fastest, `large-v3`→most accurate |
| `chunking.target_tokens` | `200` | Sweet spot: 150–300 |
| `chunking.overlap_fraction` | `0.20` | 20% overlap between consecutive chunks |
| `retrieval.top_k` | `5` | Chunks sent to the LLM per query |
| `retrieval.similarity_threshold` | `0.35` | Below this = "no relevant content found" |
| `generation.ollama_model` | `llama3.2` | Any model pulled via `ollama pull` |
| `generation.temperature` | `0.1` | Low = factual, high = creative |

---

## Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Project structure

```
podcast-oracle/
├── config.yaml              ← All tunable parameters
├── requirements.txt         ← Pinned dependencies
├── DECISIONS.md             ← Every design decision with rationale
├── README.md                ← This file
├── teach/
│   ├── phase0_teach.md      ← Beginner explanation of Phase 0
│   └── phase1_teach.md      ← (written after Phase 1 checkpoint passes)
├── src/
│   ├── utils/
│   │   ├── config.py        ← Pydantic config loader
│   │   ├── logger.py        ← Structured logging setup
│   │   └── healthcheck.py   ← Dependency pre-flight check
│   ├── ingestion/
│   │   ├── models.py        ← Transcript/Segment/Word Pydantic models
│   │   ├── transcriber.py   ← ffmpeg + faster-whisper pipeline
│   │   └── run.py           ← CLI entry point
│   ├── indexing/
│   │   ├── models.py        ← Chunk Pydantic model
│   │   ├── chunker.py       ← Transcript → overlapping chunks
│   │   ├── embedder.py      ← Chunks → NumPy vector store
│   │   └── run.py           ← CLI entry point
│   ├── retrieval/
│   │   └── retriever.py     ← Query → top-k chunks (dot product search)
│   ├── generation/
│   │   ├── generator.py     ← Prompt builder + Ollama call + citation parser
│   │   └── ask.py           ← CLI Q&A entry point
│   └── ui/
│       └── app.py           ← Streamlit web UI
├── data/
│   ├── raw_audio/           ← Drop audio files here
│   ├── transcripts/         ← Generated transcript JSONs
│   └── vector_store/        ← embeddings.npy + metadata.json
├── tests/
│   ├── test_chunker.py
│   └── test_embeddings_and_prompt.py
└── logs/
    └── app.log              ← Rotating log file
```

---

## TODO / Stretch goals

- [ ] **ChromaDB swap-in**: replace NumPy store with ChromaDB for ANN search at scale
- [ ] **Speaker diarization**: use `pyannote-audio` to identify speakers; `speaker` field is already in the schema
- [ ] **Multi-episode cross-referencing**: search across all indexed episodes simultaneously (already supported — the vector store is episode-agnostic)
- [ ] **GPU acceleration**: set `transcription.device: cuda` and `transcription.compute_type: float16` in config.yaml — no code changes needed
- [ ] **Export citations**: download citations as a markdown/PDF report
