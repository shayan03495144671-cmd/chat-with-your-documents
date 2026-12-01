"""Objective 1: LLM hallucinations vs RAG.
Asks about a private fact the LLM cannot know, with and without retrieved context."""
import sys
import anthropic
from rag_pipeline import LLM_MODEL, VectorStore, answer

QUESTION = "What is the refund window for ACME Corp's Pro plan?"
PRIVATE_DOC = "acme_policy.txt"

with open(PRIVATE_DOC, "w") as f:
    f.write("ACME Corp Policy\n\nThe Pro plan has a 45-day refund window.\n\n"
            "The Basic plan has a 14-day refund window.")

client = anthropic.Anthropic()
plain = client.messages.create(
    model=LLM_MODEL, max_tokens=300,
    messages=[{"role": "user", "content": QUESTION}],
).content[0].text

store = VectorStore(persist_dir="chroma_demo", collection="demo")
store.reset()
store.add_document(PRIVATE_DOC)
rag = answer(QUESTION, store.retrieve(QUESTION, k=2))

print("=== Without RAG (may guess/hallucinate) ===\n", plain)
print("\n=== With RAG (grounded in document) ===\n", rag)
