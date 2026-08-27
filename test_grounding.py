"""
Tests whether the system correctly declines to answer when the query is
genuinely outside the indexed content, instead of making something up.
"""
from src.retrieval.retriever import retrieve
from src.generation.generator import generate_answer

# Questions that should NOT be answerable from your indexed podcast content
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
    chunks = retrieve(q)  # uses your configured threshold — real-world behavior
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
    ])
    results.append((q, answer, declined))

print("=" * 60)
for q, a, declined in results:
    status = "DECLINED (correct)" if declined else "ANSWERED (check for hallucination)"
    print(f"\nQ: {q}")
    print(f"A: {a}")
    print(f"Status: {status}")

declined_count = sum(1 for _, _, d in results if d)
print("\n" + "=" * 60)
print(f"Correctly declined: {declined_count}/{len(results)}")
