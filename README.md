# 🧠 DocMind — Real-Time RAG Assistant

A production-ready AI assistant that lets you **chat with any PDF** using Retrieval-Augmented Generation (RAG). Built with LangChain, FAISS, HuggingFace Embeddings, and Groq LLM.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red?style=flat-square)
![Groq](https://img.shields.io/badge/LLM-Groq%20LLaMA3-orange?style=flat-square)

---

## ✨ Features

- 📄 **Upload any PDF** and start chatting instantly
- 🔍 **Semantic search** — finds the most relevant chunks, not just keyword matches
- 💬 **Conversational memory** — remembers previous questions in the session
- 📌 **Page citations** — every answer shows which page(s) it came from
- ⚡ **Fast responses** via Groq's ultra-fast LLaMA3-8B inference
- 🔒 **Hallucination guard** — only answers from document context; says "I couldn't find that" otherwise

---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
pypdf (Text Extraction, page-by-page)
    │
    ▼
RecursiveCharacterTextSplitter (chunk_size=800, overlap=100)
    │
    ▼
HuggingFace Embeddings (all-MiniLM-L6-v2, runs locally)
    │
    ▼
FAISS Vector Store (local, in-memory)
    │
    ▼
LangChain ConversationalRetrievalChain
    │   ├── Top-K Retriever (k=4)
    │   ├── ConversationBufferMemory
    │   └── Groq LLaMA3-8B (LLM)
    │
    ▼
Streamlit UI (response + page citations)
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/docmind.git
cd docmind
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
```bash
# Windows:
copy .env.example .env
# macOS/Linux:
cp .env.example .env

# Then open .env and replace the placeholder with your real key.
# Get a free key at: https://console.groq.com
```

### 5. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 📁 Project Structure

```
docmind/
├── app.py              # Streamlit UI & chat interface
├── rag_pipeline.py     # LangChain RAG chain (core logic)
├── utils.py            # PDF loading & text chunking
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variables template
├── .gitignore          # Prevents secrets from being committed
└── README.md
```

---

## 🛠️ Tech Stack

| Component     | Technology                        |
|---------------|-----------------------------------|
| Framework     | LangChain 0.2                     |
| LLM           | Groq (LLaMA3-8B-8192)             |
| Embeddings    | HuggingFace all-MiniLM-L6-v2      |
| Vector Store  | FAISS (local, in-memory)          |
| PDF Parsing   | pypdf                             |
| Frontend      | Streamlit 1.38                    |

---

## 💡 How RAG Works

1. **Indexing**: PDF is split into 800-token chunks and embedded into vectors (runs locally, no API cost)
2. **Retrieval**: User question is embedded → top-4 similar chunks fetched from FAISS
3. **Generation**: Retrieved chunks + conversation history + question sent to Groq LLaMA3 → answer generated
4. **Citations**: Source page numbers extracted from retrieved chunks and displayed alongside the answer

---

## 📝 Resume Description

> **DocMind — RAG-based PDF Assistant** | Python, LangChain, FAISS, HuggingFace, Groq, Streamlit  
> Built a conversational AI system using Retrieval-Augmented Generation (RAG) that enables users to upload PDFs and ask natural language questions with source citations. Implemented semantic chunking, local vector embeddings (all-MiniLM-L6-v2), FAISS similarity search, and multi-turn conversational memory via LangChain. Integrated Groq's LLaMA3-8B for fast inference with a hallucination guard that restricts answers strictly to document context.

---

## 🔮 Future Improvements

- [ ] Support for multiple PDFs simultaneously
- [ ] Persistent vector store (save/load between sessions)
- [ ] Re-ranking with cross-encoder for better retrieval precision
- [ ] Export chat history as PDF/markdown
- [ ] Deploy to Hugging Face Spaces / Streamlit Cloud

---

## 📄 License

MIT License — free to use and modify.
