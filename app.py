import tempfile
from pathlib import Path

import streamlit as st

from rag_pipeline import VectorStore, answer

st.set_page_config(page_title="Chat With Your Documents", page_icon="📄")
st.title("📄 Chat With Your Documents")

if "store" not in st.session_state:
    st.session_state.store = VectorStore()
    st.session_state.messages = []
store: VectorStore = st.session_state.store

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk size (chars)", 300, 1500, 800, 100)
    overlap = st.slider("Chunk overlap", 0, 400, 150, 25)
    top_k = st.slider("Top-K chunks", 1, 8, 4)
    if st.button("Index documents") and files:
        with st.spinner("Chunking and embedding..."):
            for f in files:
                path = Path(tempfile.gettempdir()) / f.name
                path.write_bytes(f.getbuffer())
                n = store.add_document(str(path), chunk_size, overlap)
                st.success(f"{f.name}: {n} chunks indexed")
    if st.button("Clear index"):
        store.reset()
        st.session_state.messages = []
        st.info("Index cleared.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if q := st.chat_input("Ask something about your documents..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        ctx = store.retrieve(q, k=top_k)
        reply = answer(q, ctx)
        st.markdown(reply)
        with st.expander("Retrieved chunks"):
            for c in ctx:
                st.caption(f"{c['source']} · p.{c['page']} · similarity {c['score']:.2f}")
                st.write(c["text"])
    st.session_state.messages.append({"role": "assistant", "content": reply})
