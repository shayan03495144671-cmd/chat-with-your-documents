# 📄 Chat With Your Documents (RAG)

Upload PDFs/text files and ask questions. Answers are grounded in your documents, which reduces LLM hallucinations.

## Pipeline

```
Document → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer
```

| Stage | Implementation |
|---|---|
| Document processing | `pypdf` for PDFs, plain read for TXT/MD |
| Chunking | Paragraph-aware, configurable size + overlap |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`), normalized |
| Vector DB | ChromaDB (persistent, cosine similarity) |
| Retrieval | Top-K semantic search |
| LLM | Claude via Anthropic API, prompted to answer only from context and cite sources |
| UI | Streamlit chat with a "Retrieved chunks" inspector |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # add your ANTHROPIC_API_KEY
streamlit run app.py
```

## Improving retrieval quality
- Tune chunk size/overlap in the sidebar (smaller = precise, larger = more context)
- Adjust Top-K
- Inspect retrieved chunks to debug bad answers
- Next ideas: re-ranking, hybrid (BM25 + vector) search, metadata filters, query rewriting

## Why RAG?
LLMs can hallucinate and don't know your private data. RAG retrieves relevant passages at query time and gives them to the LLM as context.

## Module objectives -> where they are covered

| Objective | Where |
|---|---|
| 1. LLM hallucinations & RAG | `demo_hallucination.py` (same question with vs without RAG) |
| 2. Embeddings, semantic similarity, chunking, vector DBs | `demo_similarity.py`, `rag_pipeline.py` |
| 3. Connect context to LLM, document Q&A, improve retrieval quality | `answer()` prompt, similarity threshold (`min_score`), chunk/overlap/top-K tuning in the UI |
| 4. Chat With Your Documents | `app.py` |

Run the demos: `python demo_similarity.py` and `python demo_hallucination.py`.
