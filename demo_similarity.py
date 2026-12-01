"""Objective 2: embeddings & semantic similarity.
Shows that similar *meaning* gives a high cosine score even with different words."""
from rag_pipeline import get_embedder

query = "How do I reset my password?"
sentences = [
    "Steps to recover your account login credentials",   # same meaning, different words
    "Password reset instructions for users",             # same meaning
    "The weather in Karachi is hot in June",             # unrelated
    "Best recipe for chicken biryani",                   # unrelated
]

model = get_embedder()
vecs = model.encode([query] + sentences, normalize_embeddings=True)
scores = vecs[1:] @ vecs[0]  # cosine similarity (vectors are normalized)

print(f"Query: {query}\n")
for s, sc in sorted(zip(sentences, scores), key=lambda x: -x[1]):
    print(f"{sc:.3f}  {s}")
