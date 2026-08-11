# 🧠 DocuMind AI — RAG-based Document Q&A

A production-quality **Retrieval-Augmented Generation (RAG)** application that lets you upload documents, ask natural-language questions, and receive AI-generated answers grounded in your content — with source citations.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_Interactions_API-4285F4?style=for-the-badge&logo=google&logoColor=white)

## ✨ Features

| Feature | Description |
|:---|:---|
| 📄 **Multi-format Upload** | Drag-and-drop PDF, TXT, and DOCX files |
| ✂️ **Smart Chunking** | Recursive text splitting with configurable overlap |
| 🧠 **Local Embeddings** | Free sentence-transformers model (no API cost) |
| 💾 **Persistent Storage** | ChromaDB persists your documents across sessions |
| 🔍 **Semantic Search** | Top-K vector similarity retrieval |
| 🤖 **Grounded Answers** | LLM answers ONLY from your document content |
| 📌 **Source Citations** | Every answer cites the exact file and page |
| ⚡ **Streaming** | Real-time answer generation display |
| 🔒 **Hallucination Guard** | Relevance threshold + prompt engineering |
| 🎨 **Premium UI** | Dark glassmorphism theme with animations |

## 🏗️ Architecture

```
Upload Documents → Extract Text → Split into Chunks → Generate Embeddings
                                                              ↓
User Question → Embed Query → Similarity Search (ChromaDB) → Retrieve Top-K
                                                              ↓
                              LLM (Gemini) ← Context Chunks → Answer + Citations
```

## 🌐 Deploy to Streamlit Community Cloud (free)

1. Push this repository to GitHub (see below).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **Create app** → select this repo → set the **Main file path** to `app.py`.
4. In **Advanced settings → Secrets**, add your key:
   ```
   GEMINI_API_KEY="your-google-ai-studio-api-key"
   ```
   With a server-side key set, visitors no longer need to enter one — the app
   uses it automatically.
5. Click **Deploy**. First boot takes a minute or two while the embedding model
   downloads.

> Note: on the free tier, uploaded documents and the ChromaDB index are
> **ephemeral** (they reset on app restarts). That's fine for demos — users
> just re-upload their files per session.

## 🐙 Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: DocuMind AI RAG document Q&A"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get a Google API Key
- Visit [Google AI Studio](https://aistudio.google.com/apikey)
- Create a free API key
- You'll enter it in the app's sidebar

### 3. Run the App
```bash
streamlit run app.py
```

### 4. Use It!
1. 🔑 Paste your Google API key in the sidebar
2. 📄 Upload your documents (PDF, TXT, DOCX)
3. ⚙️ Click "Process Documents"
4. 💬 Ask questions in the chat!

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|:---|:---|:---|
| **UI** | Streamlit | Interactive web interface |
| **LLM** | Gemini (Interactions API) | Answer generation |
| **Embeddings** | sentence-transformers (all-MiniLM-L6-v2) | Text vectorization |
| **Vector DB** | ChromaDB | Persistent vector storage |
| **PDF Parsing** | PyMuPDF (fitz) | Fast PDF text extraction |
| **DOCX** | python-docx | Word document support |
| **Chunking** | LangChain text splitters | Smart document splitting |

## 📁 Project Structure

```
RAG-based Document Q&A App/
├── .streamlit/config.toml     # Dark theme configuration
├── app.py                     # Main Streamlit application
├── config.py                  # Central configuration
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── utils/
│   ├── __init__.py            # Package init
│   ├── document_loader.py     # PDF/TXT/DOCX text extraction
│   ├── chunker.py             # Recursive text splitting
│   ├── embeddings.py          # Sentence-transformer wrapper
│   ├── vector_store.py        # ChromaDB operations
│   └── llm.py                 # Gemini API integration
└── data/
    └── chroma_db/             # Persistent vector storage (auto-created)
```

## ⚙️ Configuration

All settings are adjustable in `config.py` or via the in-app sidebar:

| Setting | Default | Description |
|:---|:---|:---|
| Chunk Size | 500 chars | Size of text chunks |
| Chunk Overlap | 50 chars | Overlap between chunks |
| Top-K | 5 | Number of results retrieved |
| Temperature | 0.3 | LLM creativity level |
| Similarity Threshold | 0.25 | Minimum cosine relevance score |

## 📝 Resume Value

This project demonstrates:
- **RAG Architecture** — The most in-demand AI engineering pattern
- **Embeddings & Vector Search** — Understanding semantic similarity
- **LLM Integration** — Structured prompting with grounding
- **Full-Stack AI App** — End-to-end from ingestion to UI
- **Production Practices** — Caching, persistence, error handling, modular design
