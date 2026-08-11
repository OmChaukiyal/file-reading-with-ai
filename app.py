"""
DocuMind AI — RAG-based Document Q&A Application

A premium Streamlit application that lets users upload documents (PDF, TXT, DOCX),
ask natural-language questions, and receive LLM-generated answers grounded
in the uploaded content with source citations.

Architecture:
    Upload → Extract → Chunk → Embed → Store (ChromaDB) → Query → Retrieve → Generate
"""

import streamlit as st
import time
import os
import sys

# ─── UTF-8 safe console output (avoids UnicodeEncodeError with emojis) ──
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ─── Page Configuration (MUST be first Streamlit command) ────────────
st.set_page_config(
    page_title="DocuMind AI — Document Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Imports ─────────────────────────────────────────────────────────
from config import (
    APP_TITLE, APP_ICON, APP_TAGLINE, WELCOME_MESSAGE,
    DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, DEFAULT_TOP_K,
    SIMILARITY_THRESHOLD, SUPPORTED_EXTENSIONS, CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME, OPENAI_MODEL_NAME, DEFAULT_TEMPERATURE,
)
from utils.document_loader import load_document
from utils.chunker import chunk_documents, get_chunk_stats
from utils.embeddings import EmbeddingEngine
from utils.vector_store import VectorStore
from utils.llm import OpenAILLM, format_sources_for_display, list_gemini_models


# ─── Custom CSS ──────────────────────────────────────────────────────
def inject_custom_css():
    """Inject premium dark-theme CSS with glassmorphism and animations."""
    st.markdown("""
    <style>
    /* ── Import Google Font ─────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Global ─────────────────────────────────────────────────── */
    * { font-family: 'Inter', sans-serif; }
    
    .stApp {
        background: linear-gradient(135deg, #0F0F1A 0%, #1A1A2E 50%, #16213E 100%);
    }

    /* ── Header ─────────────────────────────────────────────────── */
    .app-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
        margin-bottom: 1rem;
    }
    .app-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #8B5CF6, #06B6D4, #8B5CF6);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradient-shift 4s ease infinite;
        margin-bottom: 0.25rem;
    }
    .app-header p {
        color: #94A3B8;
        font-size: 1.05rem;
        font-weight: 300;
        letter-spacing: 0.5px;
    }
    @keyframes gradient-shift {
        0% { background-position: 0% center; }
        50% { background-position: 100% center; }
        100% { background-position: 0% center; }
    }

    /* ── Glassmorphism Cards ────────────────────────────────────── */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(139, 92, 246, 0.3);
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.1);
    }

    /* ── Source Citation Cards ──────────────────────────────────── */
    .source-card {
        background: rgba(139, 92, 246, 0.06);
        border: 1px solid rgba(139, 92, 246, 0.15);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }
    .source-card:hover {
        border-color: rgba(139, 92, 246, 0.4);
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(139, 92, 246, 0.12);
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    .source-name {
        color: #A78BFA;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .relevance-badge {
        background: linear-gradient(135deg, #8B5CF6, #06B6D4);
        color: white;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .source-text {
        color: #CBD5E1;
        font-size: 0.85rem;
        line-height: 1.5;
        margin-top: 0.25rem;
    }

    /* ── Stat Badges ───────────────────────────────────────────── */
    .stat-row {
        display: flex;
        gap: 0.75rem;
        margin: 0.75rem 0;
        flex-wrap: wrap;
    }
    .stat-badge {
        background: rgba(139, 92, 246, 0.1);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 10px;
        padding: 0.5rem 0.85rem;
        text-align: center;
        flex: 1;
        min-width: 80px;
    }
    .stat-value {
        color: #A78BFA;
        font-size: 1.3rem;
        font-weight: 700;
    }
    .stat-label {
        color: #94A3B8;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 2px;
    }

    /* ── Sidebar Styles ────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F0F1A 0%, #1A1A2E 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #A78BFA;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 1.25rem;
    }

    /* ── Chat Messages ─────────────────────────────────────────── */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.02) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
        padding: 1rem !important;
        margin-bottom: 0.75rem !important;
    }

    /* ── Buttons ────────────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #8B5CF6, #7C3AED) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        letter-spacing: 0.3px !important;
        transition: all 0.3s ease !important;
        padding: 0.5rem 1.25rem !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #7C3AED, #6D28D9) !important;
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.4) !important;
        transform: translateY(-1px) !important;
    }

    /* ── File Uploader ─────────────────────────────────────────── */
    .stFileUploader {
        border-color: rgba(139, 92, 246, 0.2) !important;
    }

    /* ── Expander ───────────────────────────────────────────────── */
    .streamlit-expanderHeader {
        background: rgba(139, 92, 246, 0.05) !important;
        border-radius: 10px !important;
    }

    /* ── Welcome Animation ─────────────────────────────────────── */
    .welcome-container {
        text-align: center;
        padding: 3rem 2rem;
        animation: fadeIn 0.8s ease-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .welcome-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
        animation: pulse 2s ease-in-out infinite;
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.1); }
    }

    /* ── Processing Animation ──────────────────────────────────── */
    .processing-step {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.5rem 0;
        color: #CBD5E1;
        animation: slideIn 0.4s ease-out;
    }
    @keyframes slideIn {
        from { opacity: 0; transform: translateX(-10px); }
        to { opacity: 1; transform: translateX(0); }
    }
    .step-icon { font-size: 1.2rem; }
    .step-done { color: #34D399; }
    .step-active { color: #8B5CF6; }

    /* ── Divider ────────────────────────────────────────────────── */
    .purple-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(139, 92, 246, 0.3), transparent);
        margin: 1rem 0;
        border: none;
    }

    /* ── Hide Streamlit Defaults ───────────────────────────────── */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)


# ─── Session State Initialization ────────────────────────────────────
def init_session_state():
    """Initialize all session state variables."""
    # Allow a server-side key via env/Streamlit secrets (e.g. GEMINI_API_KEY),
    # so deployed apps don't require every visitor to enter their own key.
    env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY") or ""

    defaults = {
        "messages": [],
        "documents_processed": False,
        "api_key": env_key,
        "api_key_valid": bool(env_key),
        "processing": False,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "temperature": DEFAULT_TEMPERATURE,
        "model_name": OPENAI_MODEL_NAME,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ─── Cached Resources ───────────────────────────────────────────────
@st.cache_resource
def get_vector_store():
    """Initialize persistent vector store (cached across reruns)."""
    return VectorStore(
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
    )

@st.cache_resource
def get_embedding_engine():
    """Initialize embedding engine (cached across reruns)."""
    return EmbeddingEngine()


# ─── Sidebar ─────────────────────────────────────────────────────────
def render_sidebar():
    """Render the sidebar with API key, upload, and settings controls."""
    with st.sidebar:
        # Logo / brand
        st.markdown(f"""
        <div style="text-align:center; padding: 0.5rem 0 0.25rem 0;">
            <span style="font-size: 2.2rem;">{APP_ICON}</span>
            <h2 style="margin:0; background: linear-gradient(135deg, #8B5CF6, #06B6D4);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            font-size: 1.4rem; font-weight: 700;">{APP_TITLE}</h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="purple-divider"></div>', unsafe_allow_html=True)

        # ── API Key ──────────────────────────────────────────────
        st.markdown("### 🔑 API Configuration")
        env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY") or ""

        if env_key and st.session_state.api_key_valid:
            st.success("✓ Using server-configured Gemini API key", icon="✅")
            st.caption("Set via `GEMINI_API_KEY` in secrets/environment.")
        else:
            api_key = st.text_input(
                "Google Gemini API Key",
                type="password",
                value=st.session_state.api_key if not env_key else "",
                placeholder="Enter your Google AI Studio API key...",
                help="Get your key at https://aistudio.google.com/apikey",
            )
            if api_key != st.session_state.api_key:
                st.session_state.api_key = api_key
                st.session_state.api_key_valid = False

            if api_key and not st.session_state.api_key_valid:
                col_a, col_b = st.columns(2)
                with col_a:
                    validate_clicked = st.button("🔐 Validate Key", use_container_width=True)
                with col_b:
                    fetch_clicked = st.button("⬇️ Fetch Models", use_container_width=True)

                if fetch_clicked:
                    with st.spinner("Fetching available Gemini models..."):
                        try:
                            names = list_gemini_models(api_key)
                            if not names:
                                st.error("❌ No Gemini models found for this key.", icon="❌")
                            else:
                                st.session_state.model_options = names
                                preferred = next(
                                    (m for m in ("gemini-3.5-flash", "gemini-3.6-flash",
                                                 "gemini-3.1-pro-preview", "gemini-3-flash",
                                                 OPENAI_MODEL_NAME) if m in names),
                                    names[0],
                                )
                                st.session_state.model_name = preferred
                                st.session_state.api_key_valid = True
                                st.rerun()
                        except Exception as e:
                            msg = str(e).encode("ascii", "replace").decode("ascii")
                            st.error(f"❌ Could not fetch models: {msg}", icon="❌")

                if validate_clicked:
                    with st.spinner("Validating API key..."):
                        try:
                            llm = OpenAILLM(
                                api_key=api_key,
                                model_name=st.session_state.model_name,
                            )
                            is_valid, error_msg = llm.validate_api_key()
                            if is_valid:
                                st.session_state.api_key_valid = True
                                st.rerun()
                            else:
                                st.error(f"❌ {error_msg}", icon="❌")
                        except Exception as e:
                            msg = str(e).encode("ascii", "replace").decode("ascii")
                            st.error(f"❌ Connection error: {msg}", icon="❌")
            elif api_key and st.session_state.api_key_valid:
                st.success("✓ API key valid!", icon="✅")

        st.markdown('<div class="purple-divider"></div>', unsafe_allow_html=True)

        # ── Document Upload ──────────────────────────────────────
        st.markdown("### 📄 Upload Documents")
        uploaded_files = st.file_uploader(
            "Drop files here",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Supported: PDF, TXT, DOCX (max 50MB each)",
        )

        if uploaded_files:
            st.caption(f"📎 {len(uploaded_files)} file(s) selected")
            if st.button("⚙️ Process Documents", use_container_width=True, type="primary"):
                process_documents(uploaded_files)

        st.markdown('<div class="purple-divider"></div>', unsafe_allow_html=True)

        # ── Document Manager ─────────────────────────────────────
        st.markdown("### 📚 Document Manager")
        vs = get_vector_store()
        stats = vs.get_collection_stats()

        if stats["total_documents"] > 0:
            st.markdown(f"""
            <div class="stat-row">
                <div class="stat-badge">
                    <div class="stat-value">{stats['total_documents']}</div>
                    <div class="stat-label">Chunks</div>
                </div>
                <div class="stat-badge">
                    <div class="stat-value">{len(stats['sources'])}</div>
                    <div class="stat-label">Sources</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            for source in stats["sources"]:
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.caption(f"📄 {source}")
                with col2:
                    if st.button("🗑️", key=f"del_{source}", help=f"Delete {source}"):
                        vs.delete_source(source)
                        st.rerun()

            st.markdown("")
            if st.button("🗑️ Clear All Documents", use_container_width=True):
                vs.clear_collection()
                st.session_state.messages = []
                st.session_state.documents_processed = False
                st.rerun()
        else:
            st.caption("No documents loaded yet.")

        st.markdown('<div class="purple-divider"></div>', unsafe_allow_html=True)

        # ── Settings ─────────────────────────────────────────────
        st.markdown("### ⚙️ Settings")
        with st.expander("Retrieval Settings", expanded=False):
            model_options = st.session_state.get("model_options", [
                "gemini-3.5-flash",
                "gemini-3.6-flash",
                "gemini-3.1-pro-preview",
                "gemini-3-flash",
                "gemini-2.5-flash",
                "gemini-2.5-pro",
            ])
            current = st.session_state.model_name
            if current not in model_options:
                model_options = [current] + [m for m in model_options if m != current]
            st.session_state.model_name = st.selectbox(
                "Gemini model",
                options=model_options,
                index=model_options.index(current),
                help="Model used to generate answers. Use '⬇ Fetch Models' in the sidebar to load only the models your account can access.",
            )
            st.session_state.top_k = st.slider(
                "Results to retrieve (Top-K)",
                min_value=1, max_value=15, value=st.session_state.top_k,
                help="Number of document chunks retrieved per query",
            )
            st.session_state.temperature = st.slider(
                "LLM Temperature",
                min_value=0.0, max_value=1.0, value=st.session_state.temperature, step=0.1,
                help="Higher = more creative, Lower = more focused",
            )

        with st.expander("Chunking Settings", expanded=False):
            st.session_state.chunk_size = st.slider(
                "Chunk Size (chars)",
                min_value=200, max_value=2000, value=st.session_state.chunk_size, step=50,
                help="Size of each text chunk for embedding",
            )
            st.session_state.chunk_overlap = st.slider(
                "Chunk Overlap (chars)",
                min_value=0, max_value=200, value=st.session_state.chunk_overlap, step=10,
                help="Overlap between consecutive chunks",
            )

        # ── Footer ───────────────────────────────────────────────
        st.markdown('<div class="purple-divider"></div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="text-align:center; padding: 0.5rem 0; color: #64748B; font-size: 0.75rem;">
            Built with ❤️ using RAG<br/>
            Embeddings: all-MiniLM-L6-v2<br/>
            LLM: OpenAI GPT-4o-mini
        </div>
        """, unsafe_allow_html=True)


# ─── Document Processing Pipeline ────────────────────────────────────
def process_documents(uploaded_files):
    """Run the full ingestion pipeline: load → chunk → embed → store."""
    st.session_state.processing = True
    progress_placeholder = st.empty()

    with progress_placeholder.container():
        all_documents = []
        all_chunks = []

        # Step 1: Extract text
        st.markdown("""
        <div class="processing-step step-active">
            <span class="step-icon">📝</span>
            <span>Extracting text from documents...</span>
        </div>
        """, unsafe_allow_html=True)
        progress_bar = st.progress(0)

        for i, file in enumerate(uploaded_files):
            try:
                docs = load_document(file)
                all_documents.extend(docs)
                progress_bar.progress((i + 1) / len(uploaded_files))
            except Exception as e:
                st.error(f"Error loading {file.name}: {e}")

        if not all_documents:
            st.error("No text could be extracted from the uploaded files.")
            st.session_state.processing = False
            return

        st.markdown(f"""
        <div class="processing-step step-done">
            <span class="step-icon">✅</span>
            <span>Extracted text from {len(all_documents)} document section(s)</span>
        </div>
        """, unsafe_allow_html=True)

        # Step 2: Chunk documents
        st.markdown("""
        <div class="processing-step step-active">
            <span class="step-icon">✂️</span>
            <span>Splitting into chunks...</span>
        </div>
        """, unsafe_allow_html=True)

        all_chunks = chunk_documents(
            all_documents,
            chunk_size=st.session_state.chunk_size,
            chunk_overlap=st.session_state.chunk_overlap,
        )
        chunk_stats = get_chunk_stats(all_chunks)

        st.markdown(f"""
        <div class="processing-step step-done">
            <span class="step-icon">✅</span>
            <span>Created {chunk_stats['total_chunks']} chunks (avg {chunk_stats['avg_chunk_length']:.0f} chars)</span>
        </div>
        """, unsafe_allow_html=True)

        # Step 3: Generate embeddings
        st.markdown("""
        <div class="processing-step step-active">
            <span class="step-icon">🧠</span>
            <span>Generating embeddings...</span>
        </div>
        """, unsafe_allow_html=True)

        embed_engine = get_embedding_engine()
        texts = [chunk.text for chunk in all_chunks]
        embeddings = embed_engine.embed_texts(texts)

        st.markdown(f"""
        <div class="processing-step step-done">
            <span class="step-icon">✅</span>
            <span>Generated {len(embeddings)} embeddings ({embed_engine.get_dimension()}d vectors)</span>
        </div>
        """, unsafe_allow_html=True)

        # Step 4: Store in ChromaDB
        st.markdown("""
        <div class="processing-step step-active">
            <span class="step-icon">💾</span>
            <span>Storing in vector database...</span>
        </div>
        """, unsafe_allow_html=True)

        vs = get_vector_store()
        chunk_ids = [chunk.chunk_id for chunk in all_chunks]
        metadatas = [chunk.metadata for chunk in all_chunks]
        num_stored = vs.add_documents(chunk_ids, texts, embeddings, metadatas)

        st.markdown(f"""
        <div class="processing-step step-done">
            <span class="step-icon">✅</span>
            <span>Stored {num_stored} chunks in ChromaDB</span>
        </div>
        """, unsafe_allow_html=True)

        st.session_state.documents_processed = True
        st.session_state.processing = False

        time.sleep(1.5)

    progress_placeholder.empty()
    st.rerun()


# ─── Chat Interface ──────────────────────────────────────────────────
def render_chat():
    """Render the main chat area with conversation history."""

    # Header
    st.markdown(f"""
    <div class="app-header">
        <h1>{APP_ICON} {APP_TITLE}</h1>
        <p>{APP_TAGLINE}</p>
    </div>
    """, unsafe_allow_html=True)

    vs = get_vector_store()
    has_docs = vs.collection_exists()

    # Show welcome or chat
    if not st.session_state.messages and not has_docs:
        render_welcome()
    elif not st.session_state.messages and has_docs:
        stats = vs.get_collection_stats()
        st.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">💬</div>
            <p style="color: #CBD5E1; font-size: 1.05rem; margin-bottom: 0.5rem;">
                <strong>{stats['total_documents']}</strong> chunks loaded from 
                <strong>{len(stats['sources'])}</strong> document(s)
            </p>
            <p style="color: #94A3B8; font-size: 0.9rem;">
                Ask me anything about your documents!
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Display conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🧠"):
            st.markdown(msg["content"])
            # Show sources if available
            if msg["role"] == "assistant" and "sources" in msg:
                render_source_citations(msg["sources"])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents...", key="chat_input"):
        handle_user_query(prompt)


def render_welcome():
    """Render an animated welcome screen."""
    st.markdown(f"""
    <div class="welcome-container">
        <div class="welcome-icon">📚</div>
        <h2 style="color: #E2E8F0; font-weight: 600; margin-bottom: 0.75rem;">
            Welcome to {APP_TITLE}
        </h2>
        <p style="color: #94A3B8; font-size: 1rem; max-width: 500px; margin: 0 auto; line-height: 1.7;">
            Upload your documents in the sidebar and ask questions. 
            I'll find answers directly from your content and cite the sources.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    cols = st.columns(3)
    features = [
        ("📄", "Multi-Format", "Upload PDFs, TXT, and DOCX files"),
        ("🔍", "Smart Search", "Semantic search across all your documents"),
        ("📌", "Source Citations", "Every answer includes exact source references"),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            st.markdown(f"""
            <div class="glass-card" style="text-align: center; min-height: 140px;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">{icon}</div>
                <h4 style="color: #E2E8F0; margin-bottom: 0.3rem; font-size: 0.95rem;">{title}</h4>
                <p style="color: #94A3B8; font-size: 0.8rem; line-height: 1.4;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)


def render_source_citations(sources):
    """Render expandable source citation cards."""
    if not sources:
        return

    with st.expander(f"📌 View Sources ({len(sources)} references)", expanded=False):
        for src in sources:
            relevance = src.get("relevance_score", 0)
            color = "#34D399" if relevance >= 80 else "#FBBF24" if relevance >= 60 else "#F87171"
            st.markdown(f"""
            <div class="source-card">
                <div class="source-header">
                    <span class="source-name">📄 {src.get('source', 'Unknown')}</span>
                    <span class="relevance-badge" style="background: {color};">{relevance:.0f}% match</span>
                </div>
                <div style="color: #94A3B8; font-size: 0.78rem;">Page {src.get('page', 'N/A')}</div>
                <div class="source-text">"{src.get('text_preview', '')}"</div>
            </div>
            """, unsafe_allow_html=True)


# ─── Query Handling ──────────────────────────────────────────────────
def handle_user_query(query: str):
    """Process a user question: retrieve → generate → display."""

    # Validate prerequisites
    if not st.session_state.api_key or not st.session_state.api_key_valid:
        st.warning("⚠️ Please enter a valid OpenAI API key in the sidebar.")
        return

    vs = get_vector_store()
    if not vs.collection_exists():
        st.warning("⚠️ Please upload and process documents first.")
        return

    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(query)

    # Generate response
    with st.chat_message("assistant", avatar="🧠"):
        # Step 1: Embed the query
        embed_engine = get_embedding_engine()
        query_embedding = embed_engine.embed_query(query)

        # Step 2: Retrieve relevant chunks
        results = vs.query(
            query_embedding=query_embedding,
            top_k=st.session_state.top_k,
        )

        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])
        distances = results.get("distances", [])

        if not documents:
            response = "I couldn't find any relevant information in your documents. Please try rephrasing your question."
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            return

        # Step 3: Check relevance threshold
        best_relevance = 1 - min(distances) if distances else 0
        if best_relevance < SIMILARITY_THRESHOLD:
            response = ("🔍 The documents don't seem to contain information closely related to your question. "
                       "The best match I found has a low relevance score. "
                       "Try rephrasing or upload documents related to your question.")
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            return

        # Step 4: Prepare context chunks for LLM
        context_chunks = []
        for doc_text, meta, dist in zip(documents, metadatas, distances):
            context_chunks.append({
                "text": doc_text,
                "source": meta.get("source", "Unknown"),
                "page": meta.get("page_number", "N/A"),
            })

        # Step 5: Generate answer with streaming
        llm = OpenAILLM(
            api_key=st.session_state.api_key,
            model_name=st.session_state.model_name,
        )

        try:
            response_placeholder = st.empty()
            full_response = ""

            for text_chunk in llm.generate_answer_stream(
                question=query,
                context_chunks=context_chunks,
                temperature=st.session_state.temperature,
            ):
                full_response += text_chunk
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"⚠️ Error generating response: {str(e)}"
            st.error(full_response)

        # Step 6: Format and display sources
        formatted_sources = format_sources_for_display(context_chunks, distances)
        render_source_citations(formatted_sources)

        # Save to message history
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": formatted_sources,
        })


# ─── Main ────────────────────────────────────────────────────────────
def main():
    """Application entry point."""
    inject_custom_css()
    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
