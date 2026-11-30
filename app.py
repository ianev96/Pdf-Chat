"""
Chat with your PDF – a RAG app.
Run:  streamlit run app.py
"""

import streamlit as st
from sentence_transformers import SentenceTransformer

from rag import (EMBED_MODEL, VectorIndex, ask_llm, build_prompt, chunk_pages,
                 load_pdf, ollama_models)

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model (first run downloads it)...")
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


# ---------- Session state ----------
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.files = []
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("📄 Documents")
    uploads = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

    if uploads and [f.name for f in uploads] != st.session_state.files:
        index = VectorIndex(load_embedder())
        total_pages = 0
        with st.spinner("Reading and indexing your documents..."):
            for f in uploads:
                pages = load_pdf(f, f.name)
                total_pages += len(pages)
                chunks = chunk_pages(pages, f.name)
                if chunks:
                    index.add(chunks)
        st.session_state.index = index
        st.session_state.files = [f.name for f in uploads]
        st.session_state.messages = []
        st.session_state.stats = (len(uploads), total_pages, len(index.chunks))

    if st.session_state.index is not None and st.session_state.index.chunks:
        n_files, n_pages, n_chunks = st.session_state.stats
        st.success(f"Indexed {n_files} file(s), {n_pages} pages, {n_chunks} chunks")
    elif st.session_state.files:
        st.warning("No readable text found. Scanned PDFs (images of text) aren't supported yet.")

    st.header("🤖 AI model")
    models = ollama_models()
    if models:
        model = st.selectbox("Ollama model", models)
        st.caption("🟢 Ollama is running")
    else:
        model = None
        st.caption("🔴 Ollama not detected: showing the most relevant passages only. "
                   "Install Ollama and run `ollama pull llama3.2` for full AI answers.")

    top_k = st.slider("Passages to retrieve", 2, 8, 4)

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Main ----------
st.title("📄 Chat with your PDF")
st.caption("Ask questions about your documents. Answers are grounded in the PDF and cite the pages they come from.")

if st.session_state.index is None or not st.session_state.index.chunks:
    st.info("👈 Upload a PDF in the sidebar to start chatting.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                st.markdown(msg["sources"])

question = st.chat_input("Ask something about your document...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    hits = st.session_state.index.search(question, k=top_k)
    sources_md = "\n\n".join(
        f"**[Source {i}] {c.source}, page {c.page}** (relevance {score:.2f})\n\n> {c.text[:400]}..."
        for i, (c, score) in enumerate(hits, start=1)
    )

    with st.chat_message("assistant"):
        if model:
            try:
                answer = st.write_stream(ask_llm(build_prompt(question, hits), model))
            except Exception as e:
                answer = f"⚠️ Couldn't reach the AI model: {e}"
                st.markdown(answer)
        else:
            answer = "Here are the most relevant passages I found:\n\n" + "\n\n".join(
                f"**Page {c.page}:** {c.text[:350]}..." for c, _ in hits
            )
            st.markdown(answer)
        with st.expander("📚 Sources"):
            st.markdown(sources_md)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources_md})
