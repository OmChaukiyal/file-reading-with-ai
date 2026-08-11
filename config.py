"""
Central configuration for the RAG Document Q&A application.

All tunable constants, model names, and prompt settings are defined here
to allow easy customization without modifying individual modules.
"""

# ─── Document Processing ────────────────────────────────────────────
SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".docx"]
MAX_FILE_SIZE_MB = 50

# ─── Chunking ────────────────────────────────────────────────────────
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
MIN_CHUNK_LENGTH = 20
CHUNK_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# ─── Embedding Model ────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ─── Vector Store ────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = "data/chroma_db"
CHROMA_COLLECTION_NAME = "rag_documents"
UPSERT_BATCH_SIZE = 100

# ─── Retrieval ───────────────────────────────────────────────────────
DEFAULT_TOP_K = 5
SIMILARITY_THRESHOLD = 0.25  # Minimum cosine similarity (1 - cosine distance) to consider

# ─── LLM ─────────────────────────────────────────────────────────────
# Google Gemini via the Interactions API (REST). Works with Google AI
# Studio API keys, including new accounts (older 2.x chat models are
# retired for new users).
OPENAI_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_TEMPERATURE = 0.3
MAX_OUTPUT_TOKENS = 2048

# ─── UI ──────────────────────────────────────────────────────────────
APP_TITLE = "DocuMind AI"
APP_ICON = "🧠"
APP_TAGLINE = "Ask your documents anything"
WELCOME_MESSAGE = """
👋 **Welcome to DocuMind AI!**

Upload your documents (PDF, TXT, or DOCX) using the sidebar, 
then ask any question — I'll find the answer from your documents 
and cite the exact sources.

**Getting started:**
1. 🔑 Enter your Google API key in the sidebar
2. 📄 Upload one or more documents
3. ⚙️ Click "Process Documents"
4. 💬 Start asking questions!
"""
