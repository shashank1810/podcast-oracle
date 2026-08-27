# Phase 0 — Environment & Scaffolding: What It Does and Why

> Written immediately after Phase 0 checkpoint passed. Read time: ~10 minutes.

---

## 1. What This Phase Actually Does

Phase 0 has no ML in it at all. It's the **foundation layer** — the equivalent
of setting up your kitchen before you cook. It does three concrete things:

1. **Creates a clean folder structure** so every future phase has a home.
   Files don't mix (audio goes in `data/raw_audio/`, not scattered on the Desktop).

2. **Locks down the exact versions** of every library in `requirements.txt`,
   so the project builds identically on any machine, any day.

3. **Runs a pre-flight checklist** (`python -m src.utils.healthcheck`) that
   inspects your system and tells you — in plain English — if anything is
   missing before you spend 20 minutes processing audio only to hit an error.

Think of it as: *"Is this kitchen ready to cook in?"* before we bring in
any ingredients.

---

## 2. The 2–3 Concepts a Beginner Most Needs to Understand

### Concept 1: Why pin dependency versions with `==`?

When you write `sentence-transformers>=2.0`, pip installs *whatever the newest
version is today*. Two months later, you (or a teammate) reinstalls and gets
version 3.1 — which changed its API. Your code silently breaks.

`sentence-transformers==3.0.1` means: **always install this exact version, no
exceptions**. The tradeoff is that you must manually update the pin when you
want to upgrade. For ML projects, this is almost always worth it — models,
tokenisers, and embedding APIs change in ways that are hard to debug.

> **Rule of thumb:** "Reproducible" means another person, on another machine,
> three years from now, can run `pip install -r requirements.txt` and get
> *exactly the same program* you tested today.

### Concept 2: Why use a virtual environment (`.venv`)?

Your system Python has packages installed globally for other programs. If this
project installs `numpy==1.26.4` globally, it might break a different project
that needs `numpy==2.0`. A `.venv` is an isolated sandbox:

```
system Python  →  global packages (don't touch)
.venv/         →  only Podcast Oracle's packages
```

You "enter" the venv by running `source .venv/bin/activate`. From that point,
`python` and `pip` refer to the venv's versions only.

### Concept 3: Why a healthcheck module instead of just trying to run things?

Bad approach: start processing audio → ffmpeg crash 2 minutes in → cryptic error.

Good approach: run `python -m src.utils.healthcheck` first → see immediately
that ffmpeg is missing → run one `apt install` command → everything works.

The healthcheck also verifies Ollama is running *and* that the right model is
pulled. Ollama being installed is not the same as Ollama serving the model —
there's a server process that must be running (`ollama serve`). The healthcheck
detects both.

---

## 3. Why We Made the Key Design Choices

### Config in YAML, validated by Pydantic

See `DECISIONS.md → [Phase 0] Config file format`. Short version: YAML supports
nested structure (`transcription.model_size`) which `.env` files don't. Pydantic
converts the raw dict into typed Python objects with range checks — so
`config.no_speech_threshold = 1.5` raises an error immediately rather than
causing a silent logic bug deep in Phase 1.

### Walk-up root detection (not `os.getcwd()`)

See `DECISIONS.md → [Phase 0] Project root detection`. When you run
`python -m src.utils.healthcheck`, Python's working directory might be your
home folder, the Desktop, or anywhere. Walking up from the `config.py` *file's*
location always finds the project root, regardless of where you run from.

### Rotating log file (not a single growing file)

After a 2-hour transcription job, a plain `app.log` could be hundreds of MB.
`RotatingFileHandler` caps it at 5MB and keeps 3 rotated backups (15MB total
worst case). See `DECISIONS.md → [Phase 0] Log rotation strategy`.

---

## 4. What Could Go Wrong (the Full Failure Surface)

Even in Phase 0, several things can break:

| Failure | Symptom | Fix |
|---|---|---|
| `python3.12-venv` not installed | `python3 -m venv` fails | `sudo apt install python3.12-venv` |
| Torch CPU wheel unavailable for your arch | pip install fails | Check PyTorch website for your platform |
| Ollama not running when healthcheck runs | "Connection refused" | `ollama serve` in a background terminal |
| llama3.2 not pulled | Healthcheck shows "model not found" | `ollama pull llama3.2` |
| ffmpeg not on PATH | Healthcheck shows ✗ ffmpeg | `sudo apt install ffmpeg` |
| config.yaml missing a section | Pydantic ValidationError on import | Restore from git or defaults kick in |
| Running healthcheck outside venv | ImportError for pydantic etc. | `source .venv/bin/activate` first |

---

## 5. One Honest "I Wasn't Fully Certain About X" Note

**Pinned package versions:** The versions in `requirements.txt` were chosen
based on latest stable releases at time of writing. There is a real possibility
that:

- `faster-whisper==1.0.3` doesn't exist on PyPI under that exact version —
  verify with: `.venv/bin/pip index versions faster-whisper`
- `sentence-transformers==3.0.1` — same check: `.venv/bin/pip index versions sentence-transformers`
- `torch==2.3.1` with the CPU-only index URL — PyTorch sometimes yanks old
  versions. If it fails, check https://download.pytorch.org/whl/cpu for
  the latest available `2.x` wheel.

If any version doesn't exist, bump to the nearest available and update
`requirements.txt` accordingly. The version numbers are a starting point,
not gospel.

---

## Files Created This Phase

```
podcast-oracle/
├── config.yaml                    ← All tunable parameters (no magic numbers in code)
├── requirements.txt               ← Pinned dependency list
├── DECISIONS.md                   ← Design decision log (read this alongside code)
├── teach/
│   └── phase0_teach.md            ← This file
├── src/
│   └── utils/
│       ├── __init__.py            ← Re-exports get_config, get_logger
│       ├── __main__.py            ← Makes `python -m src.utils.healthcheck` work
│       ├── config.py              ← Pydantic config loader
│       ├── logger.py              ← Coloured console + rotating file logger
│       └── healthcheck.py        ← Pre-flight dependency checker
└── data/
    ├── raw_audio/                 ← Drop audio files here (Phase 1)
    ├── transcripts/               ← Transcript JSONs live here (Phase 1)
    └── vector_store/              ← Embeddings + metadata live here (Phase 3)
```

---

## How to Run the Phase 0 Checkpoint

```bash
# From inside podcast-oracle/
cd /path/to/podcast-oracle

# Activate the virtual environment
source .venv/bin/activate

# Run the healthcheck
python -m src.utils.healthcheck
```

Expected output: a table of ✓/✗ per dependency. Fix any ✗ before Phase 1.
