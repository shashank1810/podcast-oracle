# DECISIONS.md — Podcast Oracle

Every time I hit a fork where more than one reasonable implementation exists,
I record it here. Entries marked **Flag for review: yes** are the ones with
the highest cost if reversed later — read those first.

---

## [Phase 0] Python version compatibility: 3.11+ vs 3.12

- **Options considered:**
  - A) Target Python 3.11+ (the spec says 3.11+)
  - B) Use 3.12 features since the user's system has 3.12.3

- **What I chose:** Target 3.11+ as a minimum but use 3.12 as the running
  interpreter. No 3.12-exclusive syntax is used, so the code runs on both.

- **Why:** The user has 3.12.3 installed — restricting to 3.11 syntax costs
  nothing and keeps the code portable if they ever deploy on a server running
  3.11. The healthcheck warns if Python < 3.11 is detected.

- **Confidence:** High

- **Flag for review:** No

---

## [Phase 0] Config file format: YAML vs .env + pydantic-settings vs TOML

- **Options considered:**
  - A) `config.yaml` — human-readable, supports nested structure, widely used
  - B) `.env` + `pydantic-settings` — simpler, but flat key-value only (no nesting)
  - C) `pyproject.toml` — modern, but unusual for ML projects

- **What I chose:** `config.yaml` with manual env-override support layered on top.

- **Why:** Nested structure (e.g., `transcription.model_size`, `generation.ollama_model`)
  is much cleaner in YAML than flat env vars. The spec explicitly mentions
  `config.yaml` as an option. Env override support is added manually so
  `pydantic-settings` isn't required just for that feature.

- **Confidence:** High

- **Flag for review:** No

---

## [Phase 0] Log rotation strategy: RotatingFileHandler vs TimedRotatingFileHandler

- **Options considered:**
  - A) `RotatingFileHandler` — rotate by file size (5MB, keep 3 backups = max 15MB)
  - B) `TimedRotatingFileHandler` — rotate daily
  - C) No rotation — single growing file

- **What I chose:** `RotatingFileHandler` with 5MB/3-backup policy.

- **Why:** For a local tool that might run one transcription job per day or per
  week, size-based rotation is more predictable than daily rotation. 15MB total
  is generous enough to cover weeks of normal use. Daily rotation would create
  many nearly-empty files for infrequent users.

- **Confidence:** High

- **Flag for review:** No

---

## [Phase 0] Pinned dependency versions: fully pinned == vs ranges

- **Options considered:**
  - A) Fully pin everything with `==` (the spec requires this)
  - B) Use `~=` (compatible release) for more flexibility
  - C) Pin only the main packages, leave transitive deps floating

- **What I chose:** Fully pin all direct dependencies with `==`.

- **Why:** The spec is explicit — `==` for reproducible builds. ML dependency
  chains are notorious for silent breakage across minor versions (e.g.,
  `sentence-transformers` 2.x vs 3.x changed the API). Full pinning is the
  only way to guarantee a consistent build environment.

- **Confidence:** High

- **Flag for review:** Yes — the pinned versions were chosen based on latest
  stable releases as of my training data. If `pip install -r requirements.txt`
  fails with resolution errors, the versions may need adjustment. Specifically:
  - `faster-whisper==1.0.3` — verify this exists: `pip index versions faster-whisper`
  - `torch==2.3.1` — CPU-only install may need `--index-url https://download.pytorch.org/whl/cpu`
  - `sentence-transformers==3.0.1` — verify: `pip index versions sentence-transformers`

---

## [Phase 0] Ollama health check: ping /api/tags vs /api/version

- **Options considered:**
  - A) `GET /api/tags` — returns list of pulled models, lets us check for llama3.2 in one shot
  - B) `GET /api/version` — simpler, but doesn't tell us if llama3.2 is pulled
  - C) `GET /` — no standard Ollama endpoint here

- **What I chose:** `GET /api/tags` — one call, two answers (server up + model present).

- **Why:** More informative in a single round-trip. The healthcheck prints which
  models ARE available if llama3.2 is missing, which helps the user understand
  what `ollama pull` has already been done.

- **Confidence:** Medium — Ollama's API surface has evolved; `/api/tags` was stable
  as of Ollama 0.1.x/0.2.x but verify the response schema if the healthcheck
  misreports models. Flag for manual verification.

- **Flag for review:** Yes — if the Ollama API changes its response format,
  the model-detection logic in `check_ollama()` may need updating.

---

## [Phase 0] Project root detection: walk-up from __file__ vs CWD vs env variable

- **Options considered:**
  - A) Walk up directory tree from `__file__` until `config.yaml` is found
  - B) Use `os.getcwd()` — assumes user always runs from project root
  - C) Env variable `PODCAST_ORACLE_ROOT` — requires user setup

- **What I chose:** Walk-up from `__file__`.

- **Why:** `os.getcwd()` breaks if you run `python -m src.utils.healthcheck` from
  a different directory (common with pytest). Walking up from the file's own
  location is robust regardless of where the command is invoked. The env var
  approach adds friction for a beginner.

- **Confidence:** High

- **Flag for review:** No

---

## [Phase 1] (placeholder — will be written during Phase 1 execution)

---

## [Phase 2] Chunking: token count method — tiktoken vs word count vs character count

> To be written during Phase 2.

---
