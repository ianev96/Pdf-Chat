"""
RAG (Retrieval-Augmented Generation) core logic.
1. Extract text from PDFs, page by page
2. Split it into overlapping chunks
3. Embed chunks into vectors with a sentence-transformer model
4. Retrieve the chunks most similar to a question (cosine similarity)
5. Ask a local LLM (via Ollama) to answer using only those chunks
"""

from dataclasses import dataclass

import numpy as np
import requests
from pypdf import PdfReader

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434"


@dataclass
class Chunk:
    text: str
    source: str   # file name
    page: int     # 1-based page number


# ---------- 1 & 2: load and chunk ----------
def load_pdf(file, name: str) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for a PDF file-like object."""
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, " ".join(text.split())))   # normalise whitespace
    return pages


def chunk_pages(pages: list[tuple[int, str]], source: str,
                chunk_words: int = 180, overlap: int = 40) -> list[Chunk]:
    """Split each page into overlapping word windows so context isn't cut mid-idea."""
    chunks = []
    step = chunk_words - overlap
    for page_no, text in pages:
        words = text.split()
        for start in range(0, max(len(words) - overlap, 1), step):
            piece = " ".join(words[start:start + chunk_words])
            if len(piece) > 30:
                chunks.append(Chunk(piece, source, page_no))
    return chunks


# ---------- 3 & 4: embed and retrieve ----------
class VectorIndex:
    """A tiny in-memory vector store using normalised embeddings + dot product."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors = None

    def add(self, chunks: list[Chunk]):
        vecs = self.embedder.encode([c.text for c in chunks], normalize_embeddings=True)
        vecs = np.asarray(vecs, dtype=np.float32)
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.vectors is None or not self.chunks:
            return []
        q = np.asarray(self.embedder.encode([query], normalize_embeddings=True), dtype=np.float32)[0]
        scores = self.vectors @ q                       # cosine similarity
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


# ---------- 5: generate ----------
def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(
        f"[Source {i}: {c.source}, page {c.page}]\n{c.text}" for i, (c, _) in enumerate(hits, start=1)
    )
    return (
        "You are a helpful assistant answering questions about the user's documents.\n"
        "Answer ONLY using the context below. If the answer is not in the context, say you "
        "couldn't find it in the document. Cite sources like [Source 1].\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def ollama_models() -> list[str]:
    """List locally installed Ollama models, or [] if Ollama isn't running."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except requests.RequestException:
        return []


def ask_llm(prompt: str, model: str):
    """Stream the answer from Ollama, yielding text pieces as they arrive."""
    import json
    with requests.post(f"{OLLAMA_URL}/api/generate",
                       json={"model": model, "prompt": prompt, "stream": True},
                       stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                data = json.loads(line)
                yield data.get("response", "")
                if data.get("done"):
                    break
