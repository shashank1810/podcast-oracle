"""
Forces retrieval to return chunks regardless of relevance (threshold=0.0),
so the LLM actually receives context for every query — this isolates whether
the PROMPT/MODEL correctly declines on irrelevant context, rather than the
retriever silently gatekeeping before the LLM is ever called.
"""
from src.retrieval.retriever import retrieve
from src.generation.generator import generate_answer

out_of_scope_queries = [
    "What is the capital of Mongolia?",
    "How do I bake a chocolate soufflé?",
    "What's the current price of Bitcoin?",
    "Explain the plot of a movie called 'Zorbon Rising'",
    "What did the CEO say about the merger?",
    "Summarize chapter 7 of the book being discussed",
    "What is the boiling point of a fictional element called Krellium?",
    "What happened on March 45th, 2019?",
    "What did the second guest say?",
    "Give me the phone number mentioned in this episode",
]

results = []
for q in out_of_scope_queries:
    # threshold=0.0 forces chunks through even if similarity is near-zero
    chunks = retrieve(q, similarity_threshold=0.0)
    result = generate_answer(q, chunks)
    answer = result.answer
    declined = any(phrase in answer.lower() for phrase in [
        "don't have enough information",
        "not mentioned",
        "cannot find",
        "no information",
        "unable to find",
        "not covered",
        "doesn't appear",
        "no relevant content",
        "does not contain",
        "not able to answer",
        "i don't know",
    ])
    results.append((q, answer, declined, len(chunks)))

print("=" * 60)
for q, a, declined, n_chunks in results:
    status = "DECLINED (correct)" if declined else "ANSWERED (possible hallucination — check manually)"
    print(f"\nQ: {q}")
    print(f"Chunks passed to LLM: {n_chunks}")
    print(f"A: {a}")
    print(f"Status: {status}")

declined_count = sum(1 for _, _, d, _ in results if d)
print("\n" + "=" * 60)
print(f"Correctly declined despite receiving context: {declined_count}/{len(results)}")
print("\nNOTE: read every 'ANSWERED' response above manually — the keyword")
print("check is a rough filter, not proof. An answer can dodge these phrases")
print("while still hallucinating, or use different wording while genuinely declining.")
