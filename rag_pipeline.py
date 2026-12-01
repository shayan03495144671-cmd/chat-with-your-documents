"""Core RAG pipeline: Document -> Chunking -> Embeddings -> Vector DB -> Retrieval -> LLM -> Answer."""
import os
import uuid
from pathlib import Path

import anthropic
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

_embedder = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


# 1. Document processing
def load_document(path: str) -> list[tuple[str, int | None]]:
    """Return a list of (text, page_number) tuples."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return [(pg.extract_text() or "", i + 1) for i, pg in enumerate(reader.pages)]
    return [(p.read_text(encoding="utf-8", errors="ignore"), None)]


# 2. Chunking (paragraph-aware, with overlap)
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            # carry overlap from the previous chunk for context continuity
            tail = current[-overlap:] if current else ""
            current = f"{tail}\n{para}".strip()
            while len(current) > chunk_size * 1.5:  # very long paragraph
                chunks.append(current[:chunk_size])
                current = current[chunk_size - overlap:]
    if current:
        chunks.append(current)
    return chunks


# 3 + 4. Embeddings + Vector DB
class VectorStore:
    def __init__(self, persist_dir: str = "chroma_db", collection: str = "docs"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.col = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add_document(self, path: str, chunk_size: int = 800, overlap: int = 150) -> int:
        name = Path(path).name
        texts, metas = [], []
        for page_text, page in load_document(path):
            for chunk in chunk_text(page_text, chunk_size, overlap):
                texts.append(chunk)
                metas.append({"source": name, "page": page or 0})
        if not texts:
            return 0
        embeddings = get_embedder().encode(texts, normalize_embeddings=True).tolist()
        ids = [str(uuid.uuid4()) for _ in texts]
        self.col.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)
        return len(texts)

    # 5. Retrieval (semantic similarity)
    def retrieve(self, query: str, k: int = 4, min_score: float = 0.25) -> list[dict]:
        if self.col.count() == 0:
            return []
        q = get_embedder().encode([query], normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=q, n_results=k)
        hits = [
            {"text": d, "source": m["source"], "page": m["page"], "score": 1 - dist}
            for d, m, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
        # Retrieval quality: drop weakly related chunks so they don't confuse the LLM
        return [h for h in hits if h["score"] >= min_score]

    def reset(self):
        self.client.delete_collection(self.col.name)
        self.col = self.client.get_or_create_collection(
            name=self.col.name, metadata={"hnsw:space": "cosine"}
        )


# 6 + 7. LLM answer grounded in retrieved context
SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided context. "
    "If the answer is not in the context, say you don't know instead of guessing. "
    "Cite sources like [filename, p.N] where relevant."
)


def answer(query: str, contexts: list[dict]) -> str:
    if not contexts:
        return "No documents indexed yet. Please upload a document first."
    context_block = "\n\n".join(
        f"[{c['source']}, p.{c['page']}]\n{c['text']}" for c in contexts
    )
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=LLM_MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {query}",
            }
        ],
    )
    return msg.content[0].text
