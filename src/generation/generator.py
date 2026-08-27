"""
LLM generation — assembles a prompt from retrieved chunks and calls Ollama (Phase 4).

What this module does:
    Takes a user's question + the top-k retrieved chunks and:
    1. Builds a structured prompt that grounds the LLM in only the provided context.
    2. Calls Ollama's local API to get an answer.
    3. Parses citation markers ([1], [2], …) back to the source chunk metadata.

Why ground the LLM in context?
    Without grounding, an LLM answers from its training data — which may be
    outdated, wrong, or simply unrelated to your specific podcast. With grounding,
    we tell the model: "Answer ONLY from these transcript excerpts." This is the
    core idea of RAG (Retrieval-Augmented Generation).

    The cost of this approach: if the transcript doesn't contain the answer, the
    model should say "I don't know" — not hallucinate. We enforce this in the
    system prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.retrieval.retriever import RetrievalResult
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Response dataclass ────────────────────────────────────────────────────────

@dataclass
class GenerationResult:
    """
    The complete output of the generation step.

    Attributes:
        answer:    The LLM's synthesised answer text.
        citations: List of source chunks the answer draws from,
                   in the order they were referenced ([1], [2], …).
        raw_chunks: All retrieved chunks (even if not cited inline),
                    used as a fallback display if citation parsing fails.
    """

    answer: str
    citations: list[RetrievalResult] = field(default_factory=list)
    raw_chunks: list[RetrievalResult] = field(default_factory=list)


# ── Prompt construction ───────────────────────────────────────────────────────

def build_prompt(query: str, chunks: list[RetrievalResult]) -> str:
    """
    Build the full prompt to send to the LLM.

    Prompt structure:
        [System instruction: answer only from context, cite with [N]]
        [Numbered context blocks, one per chunk]
        [User question]

    Why numbered citations?
        Including [1], [2], … reference markers in the context blocks tells
        the model which chunk is which. The model can then write "According
        to [1]…" — giving us a handle to map citations back to timestamps.

    Args:
        query:  The user's question string.
        chunks: Retrieved chunks to use as context.

    Returns:
        Full prompt string ready to send to Ollama.
    """
    # Build the context section — each chunk gets a numbered label
    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        # Format timestamp as MM:SS for readability in the prompt
        start_sec = chunk.start_ms // 1000
        minutes, seconds = divmod(start_sec, 60)
        timestamp_str = f"{minutes:02d}:{seconds:02d}"

        context_blocks.append(
            f"[{i}] (Episode: {chunk.episode_id[:8]}… | Time: {timestamp_str})\n"
            f"{chunk.text}"
        )

    context_str = "\n\n".join(context_blocks)

    prompt = f"""You are an assistant that answers questions about podcast transcripts.

IMPORTANT RULES:
1. Answer ONLY using the context excerpts provided below. Do not use outside knowledge.
2. If the context does not contain enough information to answer the question, say exactly:
   "I don't have enough information in the transcript to answer this question."
3. When you use information from a context excerpt, cite it inline using its number, like [1] or [2].
4. Be concise and factual. Quote the transcript directly when helpful.

CONTEXT EXCERPTS:
{context_str}

QUESTION: {query}

ANSWER:"""

    return prompt


# ── Citation parser ───────────────────────────────────────────────────────────

def parse_citations(
    answer: str,
    chunks: list[RetrievalResult],
) -> list[RetrievalResult]:
    """
    Extract citation markers from the answer and map them to source chunks.

    Looks for patterns like [1], [2], [1,2], etc. in the answer text and
    returns the corresponding RetrievalResult objects.

    Fallback behaviour:
        If no valid citation markers are found, returns all chunks (so the
        UI always has sources to display, even if the LLM didn't cite inline).

    Args:
        answer: The raw LLM response text.
        chunks: The chunks passed to the LLM (0-indexed, but cited as 1-indexed).

    Returns:
        Ordered list of cited RetrievalResult objects (deduplicated).
    """
    # Find all [N] patterns in the answer, e.g. [1], [2], [1,2], [3]
    citation_pattern = re.compile(r"\[(\d+(?:,\s*\d+)*)\]")
    matches = citation_pattern.findall(answer)

    if not matches:
        logger.debug("No citation markers found in LLM response — returning all chunks as sources")
        return chunks  # Fallback: show all retrieved chunks

    # Collect unique citation numbers (1-indexed in prompt, 0-indexed in chunks)
    cited_indices: list[int] = []
    seen: set[int] = set()
    for match in matches:
        for num_str in match.split(","):
            num = int(num_str.strip())
            chunk_idx = num - 1  # Convert 1-indexed citation to 0-indexed list
            if 0 <= chunk_idx < len(chunks) and chunk_idx not in seen:
                cited_indices.append(chunk_idx)
                seen.add(chunk_idx)

    cited = [chunks[i] for i in cited_indices]

    if not cited:
        logger.debug("Citation numbers out of range — falling back to all chunks")
        return chunks

    return cited


# ── Ollama call ───────────────────────────────────────────────────────────────

def call_ollama(prompt: str) -> str:
    """
    Send a prompt to the local Ollama server and return the response text.

    Ollama runs as a local server (default: http://localhost:11434).
    It exposes a simple REST API — we use the `ollama` Python client
    which wraps that API.

    Args:
        prompt: Full prompt string (system + context + question).

    Returns:
        The model's response text.

    Raises:
        ConnectionError: If Ollama server is not running.
        RuntimeError:    If the model is not loaded or the call times out.
    """
    try:
        import ollama as ollama_client
    except ImportError:
        raise ImportError(
            "ollama Python client not installed. Run: pip install ollama==0.2.1"
        )

    config = get_config()
    model_name = config.generation.ollama_model

    logger.info("Calling Ollama model '%s'…", model_name)

    try:
        response = ollama_client.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": config.generation.temperature,
                "num_predict": config.generation.max_tokens,
            },
        )
        answer = response["message"]["content"]
        logger.info("Ollama response received (%d chars)", len(answer))
        return answer

    except Exception as exc:
        error_msg = str(exc).lower()
        if "connection" in error_msg or "refused" in error_msg:
            raise ConnectionError(
                "Cannot connect to Ollama server at http://localhost:11434.\n"
                "Start it with: ollama serve\n"
                "Then verify: curl http://localhost:11434/api/tags"
            ) from exc
        if "not found" in error_msg or "pull" in error_msg:
            raise RuntimeError(
                f"Model '{model_name}' is not available in Ollama.\n"
                f"Pull it first: ollama pull {model_name}"
            ) from exc
        raise RuntimeError(
            f"Ollama call failed unexpectedly: {exc}"
        ) from exc


# ── Main pipeline ─────────────────────────────────────────────────────────────

def generate_answer(
    query: str,
    chunks: list[RetrievalResult],
) -> GenerationResult:
    """
    Full generation pipeline: query + chunks → answer with citations.

    Args:
        query:  The user's question.
        chunks: Top-k retrieved chunks from the retriever.

    Returns:
        GenerationResult with answer text and cited source chunks.
    """
    if not chunks:
        return GenerationResult(
            answer="No relevant content was found in the indexed transcripts for your question.",
            citations=[],
            raw_chunks=[],
        )

    # Build and send prompt
    prompt = build_prompt(query, chunks)
    logger.debug("Prompt length: %d chars", len(prompt))

    raw_answer = call_ollama(prompt)

    # Parse citations from the answer
    citations = parse_citations(raw_answer, chunks)

    return GenerationResult(
        answer=raw_answer,
        citations=citations,
        raw_chunks=chunks,
    )
