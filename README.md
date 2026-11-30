# 📄 Chat with your PDF (RAG)

Upload any PDF and ask questions about it in a chat. Answers are **grounded in the document** and **cite the pages** they come from.

Built with **Retrieval-Augmented Generation (RAG)**: instead of relying on what a language model memorised, the app first finds the most relevant parts of your document, then has the model answer using only those parts. Runs **100% locally and free**: no API keys, and your documents never leave your computer.

## ✨ Features
- **Multi-PDF upload**: chat across several documents at once
- **Semantic search**: finds relevant passages by meaning, not just keywords
- **Cited answers**: every answer shows its sources with file name, page number and relevance score
- **Streaming responses** from a local LLM
- **Works without an LLM too**: if Ollama isn't installed, it returns the most relevant passages
- **Private**: everything runs on your own machine

## 🧠 How it works
```
PDF ──► extract text per page ──► split into overlapping chunks ──► embed (MiniLM)
                                                                        │
Question ──► embed ──► cosine similarity search ──► top-k chunks ◄──────┘
                                                        │
                                 prompt with context ──► local LLM (Ollama) ──► cited answer
```
1. **Ingestion**: text is extracted page by page and split into ~180-word chunks with 40-word overlap so ideas aren't cut in half
2. **Embedding**: each chunk is converted into a 384-dimensional vector with `all-MiniLM-L6-v2`
3. **Retrieval**: the question is embedded and compared to every chunk with cosine similarity; the top-k chunks are selected
4. **Generation**: the chunks are placed into a prompt that tells the LLM to answer only from that context and cite its sources

## 🛠️ Tech Stack
Python · Streamlit · Sentence-Transformers · NumPy · PyPDF · Ollama (Llama 3.2)

## 🚀 Run it locally
```bash
git clone https://github.com/ianev96/pdf-chat.git
cd pdf-chat
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For full AI answers, install [Ollama](https://ollama.com) and download a model:
```bash
ollama pull llama3.2
```

Then start the app:
```bash
streamlit run app.py
```

## 📁 Project structure
| File | Purpose |
|---|---|
| `rag.py` | PDF loading, chunking, vector index, retrieval and LLM calls |
| `app.py` | Streamlit chat interface |

## 🔮 Future improvements
- OCR support for scanned PDFs
- Persistent vector database (FAISS / ChromaDB)
- Conversation memory for follow-up questions
- Answer evaluation (faithfulness and relevance scores)

---
Built by [Evangelin](https://github.com/ianev96)
