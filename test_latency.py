"""
Measures real query-to-retrieval latency against the actual indexed vector store.
"""
import time
import statistics

from src.retrieval.retriever import retrieve, load_vector_store

# Replace these with questions relevant to whatever you actually indexed
test_queries = [
    "What was discussed about the main topic?",
    "Give me a summary of the key points",
    "What did the speaker say near the beginning?",
    "Was there any discussion of numbers or statistics?",
    "What examples were given?",
] * 4  # 20 total — swap in 20 real distinct queries if you have them

# Report index size for context (latency is meaningless without knowing N)
embeddings, metadata = load_vector_store()
chunk_count = len(metadata) if metadata else 0

latencies = []
for q in test_queries:
    start = time.perf_counter()
    results = retrieve(q)
    end = time.perf_counter()
    latencies.append((end - start) * 1000)  # ms

print(f"Indexed chunks: {chunk_count}")
print(f"Queries run: {len(latencies)}")
print(f"Min latency: {min(latencies):.3f} ms")
print(f"Max latency: {max(latencies):.3f} ms")
print(f"Mean latency: {statistics.mean(latencies):.3f} ms")
print(f"Median latency: {statistics.median(latencies):.3f} ms")
