import os
import tempfile
import streamlit as st
import chromadb
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document, PromptTemplate
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes, SemanticSplitterNodeParser
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.retrievers import RecursiveRetriever, QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.postprocessor import LLMRerank
from llama_index.readers.web import SimpleWebPageReader
from typing import TypedDict, Annotated, List, Union
from langgraph.graph import StateGraph, END

# ── Agentic Routing Logic (LangGraph) ──────────────────────────

class AgentState(TypedDict):
    query: str
    route: str # 'rag', 'chat'
    response: str
    sources: List[dict]

def router_node(state: AgentState):
    """Classify the user query into RAG or CHAT."""
    prompt = (
        "Classify the following user query into 'rag' or 'chat'.\n"
        "Rules:\n"
        "- 'rag': Questions about specific knowledge, data, or documents.\n"
        "- 'chat': Greetings, general questions, or casual conversation.\n"
        f"Query: {state['query']}\n"
        "Classification (return ONLY 'rag' or 'chat'):"
    )
    # Use a fresh LLM call for routing to avoid context pollution
    response = Settings.llm.complete(prompt).text.strip().lower()
    return {"route": "rag" if "rag" in response else "chat"}

def rag_node(state: AgentState):
    """Execute the Advanced RAG pipeline."""
    index, _, bm25_retriever = load_index()
    reranker = LLMRerank(top_n=3, llm=Settings.llm)
    
    # We use all nodes for vector search now that we moved to Semantic Chunking
    vector_retriever = index.as_retriever(similarity_top_k=5)
    
    if bm25_retriever:
        retriever = QueryFusionRetriever(
            [vector_retriever, bm25_retriever],
            similarity_top_k=5, num_queries=1,
            mode="reciprocal_rerank", use_async=False
        )
    else:
        retriever = vector_retriever
        
    query_engine = index.as_query_engine(
        retriever=retriever,
        node_postprocessors=[reranker],
        text_qa_template=QA_PROMPT
    )
    
    response_obj = query_engine.query(state['query'])
    
    sources = []
    for node in response_obj.source_nodes:
        sources.append({
            "text": node.node.get_content(),
            "score": node.score,
            "source": node.node.metadata.get("source", ""),
            "timestamp_label": node.node.metadata.get("timestamp_label", ""),
            "start_time": node.node.metadata.get("start_time", 0),
            "file_name": node.node.metadata.get("file_name", "")
        })
        
    return {"response": str(response_obj), "sources": sources}

def chat_node(state: AgentState):
    """Execute direct LLM chat."""
    response = Settings.llm.complete(state['query']).text
    return {"response": response, "sources": []}

def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("router", router_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("chat", chat_node)
    
    workflow.set_entry_point("router")
    workflow.add_conditional_edges(
        "router",
        lambda x: x["route"],
        {"rag": "rag", "chat": "chat"}
    )
    workflow.add_edge("rag", END)
    workflow.add_edge("chat", END)
    return workflow.compile()

AGENT_GRAPH = build_graph()

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
load_dotenv()

MODEL_NAME  = os.getenv("MODEL_NAME",  "llama3.1:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION  = "any_rag_collection"

st.set_page_config(
    page_title="RAGi — Local AI Assistant",
    page_icon="🧠",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    color: #e6edf3;
  }
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #1c2128 100%);
    border-right: 1px solid #30363d;
  }
  [data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
    backdrop-filter: blur(8px);
  }
  [data-testid="stChatInput"] textarea {
    background: #1c2128 !important;
    border: 1px solid #388bfd !important;
    border-radius: 10px !important;
    color: #e6edf3 !important;
  }
  .streamlit-expanderHeader {
    background: rgba(56, 139, 253, 0.10);
    border-radius: 8px;
    font-size: 0.82em;
    color: #79c0ff;
  }
  [data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 8px;
  }
  .stButton > button {
    background: linear-gradient(135deg, #238636, #2ea043);
    color: white; border: none; border-radius: 8px;
    font-weight: 600; transition: all 0.2s ease;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #2ea043, #3fb950);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(46,160,67,0.4);
  }
  .stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03);
    border-radius: 10px;
    padding: 4px;
    border: 1px solid #30363d;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #8b949e;
    font-weight: 500;
  }
  .stTabs [aria-selected="true"] {
    background: rgba(56,139,253,0.15) !important;
    color: #58a6ff !important;
  }
  .ingest-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
  }
  .ragi-logo {
    font-size: 1.8rem; font-weight: 700;
    background: linear-gradient(90deg, #58a6ff, #79c0ff, #56d364);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
  }
  .ragi-sub { font-size: 0.78rem; color: #8b949e; margin-bottom: 1.5rem; }

  /* uploaded file tag colors */
  .tag-doc  { background:#1f3a5f; color:#79c0ff; border-radius:6px; padding:2px 8px; font-size:0.78em; }
  .tag-web  { background:#1e3a2f; color:#56d364; border-radius:6px; padding:2px 8px; font-size:0.78em; }
  .tag-yt   { background:#3a1a1a; color:#f78166; border-radius:6px; padding:2px 8px; font-size:0.78em; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def get_chroma_collection():
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    return db.get_or_create_collection(COLLECTION)


@st.cache_resource(show_spinner=False)
def get_settings():
    Settings.llm = Ollama(model=MODEL_NAME, request_timeout=180.0)
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL)
    # ── Improved Chunking ──
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    return True

QA_PROMPT_TMPL = (
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query.\n"
    "Please be concise and direct. If the answer is not in the context, "
    "state that you do not know. do not hallucinate.\n"
    "Query: {query_str}\n"
    "Answer: "
)
QA_PROMPT = PromptTemplate(QA_PROMPT_TMPL)


def load_index():
    get_settings()
    collection = get_chroma_collection()
    vector_store = ChromaVectorStore(chroma_collection=collection)
    
    # 📝 Persistent Docstore for Hierarchical Retrieval (Parent-Child)
    docstore_path = os.path.join(CHROMA_PATH, "docstore.json")
    if os.path.exists(docstore_path):
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            persist_dir=CHROMA_PATH # Loads docstore.json if present
        )
    else:
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
    index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
    
    # 🔍 Hybrid Search Support (BM25)
    # We build the BM25 retriever from the leaf nodes stored in the index
    nodes = list(storage_context.docstore.docs.values())
    leaf_nodes = [n for n in nodes if n.id_ in index.index_struct.nodes_dict]
    if leaf_nodes:
        bm25_retriever = BM25Retriever.from_defaults(nodes=leaf_nodes, similarity_top_k=5)
    else:
        bm25_retriever = None
        
    return index, collection, bm25_retriever


def ingest_documents(docs: list, source_label: str) -> int:
    """Embed and store LlamaIndex Document objects using Semantic Chunking."""
    get_settings()
    collection = get_chroma_collection()
    vector_store = ChromaVectorStore(chroma_collection=collection)
    
    # 🧠 Semantic Chunking (Embeddings-based topic splitting)
    # This is more accurate than fixed-size chunking for technical notes.
    node_parser = SemanticSplitterNodeParser(
        buffer_size=1, breakpoint_percentile_threshold=95, 
        embed_model=Settings.embed_model
    )
    nodes = node_parser.get_nodes_from_documents(docs)
    
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    storage_context.docstore.add_documents(nodes)
    storage_context.persist(persist_dir=CHROMA_PATH)
    
    VectorStoreIndex(nodes, storage_context=storage_context, show_progress=False)
    return len(nodes)


def get_youtube_transcript(url: str) -> str:
    """Fetch caption-based transcript from a YouTube URL."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        import re
        match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
        if not match:
            raise ValueError("Could not extract video ID from URL.")
        video_id = match.group(1)
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = " ".join(entry["text"] for entry in transcript)
        return text
    except ImportError:
        raise ImportError("youtube-transcript-api is not installed. Run: pip install youtube-transcript-api")


def transcribe_youtube_whisper(url: str, model_size: str = "base", status_cb=None):
    """
    Download audio from a YouTube URL and transcribe with segment timestamps.
    Returns: List[Document], detected_lang, device
    """
    try:
        import yt_dlp
    except ImportError:
        raise ImportError("yt-dlp is not installed. Run: pip install yt-dlp")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError("faster-whisper is not installed. Run: pip install faster-whisper")

    import tempfile
    import shutil

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        winget_base = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
        if os.path.isdir(winget_base):
            for pkg_dir in os.listdir(winget_base):
                if "FFmpeg" in pkg_dir or "ffmpeg" in pkg_dir:
                    candidate = os.path.join(winget_base, pkg_dir)
                    for root, _, files in os.walk(candidate):
                        if "ffmpeg.exe" in files:
                            ffmpeg_path = os.path.join(root, "ffmpeg.exe")
                            break
                    if ffmpeg_path: break

    if not ffmpeg_path:
        raise FileNotFoundError("ffmpeg not found. Please install: winget install -e --id Gyan.FFmpeg")

    ffmpeg_dir = os.path.dirname(ffmpeg_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_template = os.path.join(tmpdir, "audio.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "ffmpeg_location": ffmpeg_dir,
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "128"}],
            "quiet": True, "no_warnings": True,
        }
        if status_cb: status_cb("⬇️ Downloading audio...")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        audio_path = None
        for fname in os.listdir(tmpdir):
            if fname.endswith((".mp3", ".m4a", ".wav", ".ogg", ".webm")):
                audio_path = os.path.join(tmpdir, fname); break
        if not audio_path: raise FileNotFoundError("Audio download failed.")

        if status_cb: status_cb(f"🔊 Loading Whisper `{model_size}` (auto device)...")
        model = WhisperModel(model_size, device="auto", compute_type="auto")
        device = getattr(model, "device", "cpu")

        if status_cb:
            dev_label = "🖥️ GPU" if device == "cuda" else "💻 CPU"
            status_cb(f"🎙️ Transcribing on {dev_label} — this may take a moment...")
        
        segments, info = model.transcribe(audio_path, beam_size=5)
        
        docs = []
        for seg in segments:
            # Create a Document for each segment to preserve timestamps
            mm = int(seg.start // 60)
            ss = int(seg.start % 60)
            timestamp_label = f"{mm:02d}:{ss:02d}"
            
            docs.append(Document(
                text=seg.text.strip(),
                metadata={
                    "source": url,
                    "start_time": seg.start,
                    "timestamp_label": timestamp_label,
                    "type": "youtube_transcript"
                }
            ))

    detected_lang = getattr(info, "language", "unknown")
    return docs, detected_lang, device


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="ragi-logo">🧠 RAGi</div>', unsafe_allow_html=True)
    st.markdown('<div class="ragi-sub">Local AI · GPU-Powered · Private</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**⚙️ Active Models**")
    st.code(f"LLM:    {MODEL_NAME}\nEmbed:  {EMBED_MODEL}", language="text")

    st.divider()
    st.markdown("**📚 Knowledge Base**")
    try:
        col = get_chroma_collection()
        doc_count = col.count()
        c1, c2 = st.columns(2)
        c1.metric("Chunks", doc_count)
        c2.metric("Store", "ChromaDB")
        if doc_count == 0:
            st.warning("Empty — add content in the **Knowledge Base** tab.")
        else:
            st.success(f"✅ {doc_count} chunks indexed")
    except Exception as e:
        st.error(f"DB error: {e}")

    st.divider()
    st.markdown("**🎛️ Query Settings**")
    top_k = st.slider("Top-K sources", 1, 10, 3)
    sim_threshold = st.slider(
        "Similarity threshold",
        min_value=0.0, max_value=1.0,
        value=0.0, step=0.05,
        help="0.0 = no filter (recommended for nomic-embed-text). Raise if answers contain irrelevant content."
    )
    streaming = st.toggle("Stream responses", value=True)

    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    if st.button("🔴 Clear Knowledge Base", type="primary"):
        try:
            col = get_chroma_collection()
            col.delete()
            
            # Also clear the persistent docstore if it exists
            docstore_path = os.path.join(CHROMA_PATH, "docstore.json")
            if os.path.exists(docstore_path):
                os.remove(docstore_path)
                
            st.success("Knowledge Base cleared! Please re-ingest your documents.")
            st.rerun()
        except Exception as e:
            st.error(f"Error clearing DB: {e}")


# ─────────────────────────────────────────────────────────────
# Main — Tabs
# ─────────────────────────────────────────────────────────────
tab_chat, tab_kb = st.tabs(["💬 Chat", "📥 Knowledge Base"])

# ═══════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ═══════════════════════════════════════════════════════════
with tab_chat:
    st.markdown("## 💬 Chat with your Documents")
    st.caption(f"Powered by `{MODEL_NAME}` via Ollama · Vector store: ChromaDB · Embeddings: `{EMBED_MODEL}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📎 {len(msg['sources'])} source(s)", expanded=False):
                    for i, src in enumerate(msg["sources"], 1):
                        score = src.get("score", "N/A")
                        score_str = f"{score:.3f}" if isinstance(score, float) else score
                        
                        # Timestamp Badge for YouTube
                        ts_badge = ""
                        if src.get("timestamp_label") and src.get("source"):
                            raw_seconds = int(float(src.get("start_time", 0)))
                            url_with_ts = f"{src['source']}&t={raw_seconds}s"
                            ts_badge = f"🎬 [@ {src['timestamp_label']}]({url_with_ts}) · "
                            
                        st.markdown(f"**Source {i}** · {ts_badge}Relevance: `{score_str}`")
                        st.markdown(f"> {src['text'][:500]}{'...' if len(src['text'])>500 else ''}")
                        if src.get("file_name"):
                            st.caption(f"📄 {src['file_name']}")
                        st.markdown("---")

    if prompt := st.chat_input("Ask anything about your documents..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            try:
                with st.spinner("🤖 Thinking..."):
                    # Run the LangGraph Agentic Workflow
                    initial_state = {"query": prompt, "route": "", "response": "", "sources": []}
                    final_result = AGENT_GRAPH.invoke(initial_state)

                    full_response = final_result["response"]
                    sources_data = final_result["sources"]
                    
                    if final_result["route"] == "rag":
                        st.caption("✅ Routed to **Knowledge Base**")
                    else:
                        st.caption("💬 Routed to **General Chat**")
                        
                    st.markdown(full_response)
                if not full_response or full_response.strip() in ("Empty Response", ""):
                    hint = (
                        "⚠️ **No relevant chunks passed the similarity filter.**\n\n"
                        "Try lowering the **Similarity threshold** slider in the sidebar "
                        "or ensure your documents are indexed correctly."
                    )
                    st.warning(hint)

                # Append assistant message to history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": full_response,
                    "sources": sources_data
                })
                # Show sources again immediately for the new message
                if sources_data:
                    with st.expander(f"📎 {len(sources_data)} source(s)", expanded=False):
                        for i, src in enumerate(sources_data, 1):
                            score = src.get("score", "N/A")
                            score_str = f"{score:.3f}" if isinstance(score, float) else score
                            ts_badge = ""
                            if src.get("timestamp_label"):
                                raw_seconds = int(float(src.get("start_time", 0)))
                                ts_badge = f"🎬 [@ {src['timestamp_label']}]({src['source']}&t={raw_seconds}s) · "
                            st.markdown(f"**Source {i}** · {ts_badge}Relevance: `{score_str}`")
                            st.markdown(f"> {src['text'][:500]}...")

            except Exception as e:
                st.error(f"❌ Error generating response: {e}")
                import traceback
                st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════
# TAB 2 — KNOWLEDGE BASE MANAGEMENT
# ═══════════════════════════════════════════════════════════
with tab_kb:
    st.markdown("## 📥 Build your Knowledge Base")
    st.caption("Upload documents, paste website URLs, or drop a YouTube link — all indexed locally on your GPU.")

    # ── Ingestion history (session state) ──
    if "ingest_log" not in st.session_state:
        st.session_state.ingest_log = []

    col_left, col_right = st.columns([3, 2], gap="large")

    # ──────────────────────────────────────
    # LEFT: input panels
    # ──────────────────────────────────────
    with col_left:

        # ── 1. File Upload ──────────────────
        st.markdown("### 📄 Upload Documents")
        st.markdown('<div class="ingest-card">', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Drag & drop files here",
            type=["pdf", "txt", "md", "docx", "csv"],
            accept_multiple_files=True,
            help="Supports PDF, TXT, Markdown, DOCX, CSV",
            label_visibility="collapsed",
        )
        if uploaded_files:
            st.write(f"**{len(uploaded_files)} file(s) selected:**")
            for f in uploaded_files:
                size_kb = f.size / 1024
                st.markdown(f"&nbsp;&nbsp;• `{f.name}` — {size_kb:.1f} KB")

        if st.button("⚡ Ingest Files", disabled=not uploaded_files, key="btn_files"):
            progress = st.progress(0, text="Saving files...")
            all_docs = []
            with tempfile.TemporaryDirectory() as tmpdir:
                for i, f in enumerate(uploaded_files):
                    fp = os.path.join(tmpdir, f.name)
                    with open(fp, "wb") as out:
                        out.write(f.getbuffer())
                    progress.progress((i + 1) / len(uploaded_files), text=f"Reading `{f.name}`...")
                docs = SimpleDirectoryReader(tmpdir).load_data()
                all_docs.extend(docs)

            progress.progress(0.8, text="Embedding & indexing...")
            try:
                n = ingest_documents(all_docs, "file")
                progress.progress(1.0, text="Done!")
                st.success(f"✅ Indexed **{n} chunks** from {len(uploaded_files)} file(s).")
                for f in uploaded_files:
                    st.session_state.ingest_log.append({
                        "type": "📄 Document", "source": f.name, "chunks": n
                    })
                st.rerun()
            except Exception as e:
                progress.empty()
                st.error(f"❌ {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── 2. Website URL ─────────────────
        st.markdown("### 🌐 Website / Web Page")
        st.markdown('<div class="ingest-card">', unsafe_allow_html=True)
        web_input = st.text_area(
            "Enter one URL per line",
            placeholder="https://example.com/docs\nhttps://another-page.com/article",
            height=100,
            label_visibility="collapsed",
        )
        if st.button("⚡ Ingest URLs", key="btn_web"):
            urls = [u.strip() for u in web_input.strip().splitlines() if u.strip()]
            if not urls:
                st.warning("Please enter at least one URL.")
            else:
                with st.spinner(f"Crawling {len(urls)} page(s)..."):
                    try:
                        docs = SimpleWebPageReader(html_to_text=True).load_data(urls)
                        n = ingest_documents(docs, "web")
                        st.success(f"✅ Indexed **{n} chunks** from {len(urls)} URL(s).")
                        for url in urls:
                            st.session_state.ingest_log.append({
                                "type": "🌐 Website", "source": url, "chunks": n // len(urls)
                            })
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── 3. YouTube URL ─────────────────
        st.markdown("### 🎬 YouTube Video")
        st.markdown('<div class="ingest-card">', unsafe_allow_html=True)

        yt_input = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )

        # Mode toggle
        use_whisper = st.toggle(
            "🎙️ Local Whisper (no captions needed — GPU transcription)",
            value=False,
            help="Downloads audio and transcribes locally on your RTX 5060 Ti. Works on ANY video, even without subtitles."
        )

        if use_whisper:
            whisper_model = st.select_slider(
                "Whisper model size",
                options=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                value="small",
                help="Larger = more accurate but slower first load. With 16 GB VRAM, large-v3 works great."
            )
            # Show VRAM/speed estimates
            vram_map = {
                "tiny":     ("~1 GB",  "⚡ Fastest"),
                "base":     ("~1 GB",  "⚡ Very fast"),
                "small":    ("~2 GB",  "✅ Recommended"),
                "medium":   ("~5 GB",  "✅ High accuracy"),
                "large-v2": ("~10 GB", "🏆 Near-human"),
                "large-v3": ("~10 GB", "🏆 Best accuracy"),
            }
            vram, speed = vram_map.get(whisper_model, ("-", "-"))
            st.caption(f"VRAM: `{vram}` · Speed: {speed} · First run downloads model weights (~once)")
            ingest_label = "⚡ Download & Transcribe (GPU)"
        else:
            whisper_model = None
            st.caption("Uses YouTube's auto-generated or manual captions. Fast, but requires captions to exist.")
            ingest_label = "⚡ Ingest via Captions"

        # Prerequisite hint
        if use_whisper:
            with st.expander("📋 Requirements for local Whisper", expanded=False):
                st.markdown("""
**Install once:**
```powershell
.venv\\Scripts\\python.exe -m pip install faster-whisper yt-dlp
```
**FFmpeg** must also be installed (used for audio extraction):
```powershell
winget install -e --id Gyan.FFmpeg
```
Then restart your terminal so `ffmpeg` is on PATH.
""")

        if st.button(ingest_label, key="btn_yt"):
            if not yt_input.strip():
                st.warning("Please enter a YouTube URL.")
            else:
                status_placeholder = st.empty()
                try:
                    if use_whisper:
                        # Local GPU transcription
                        def update_status(msg):
                            status_placeholder.info(msg)

                        whisper_docs, lang, used_device = transcribe_youtube_whisper(
                            yt_input.strip(),
                            model_size=whisper_model,
                            status_cb=update_status,
                        )
                        device_badge = "🖥️ GPU" if used_device == "cuda" else "💻 CPU (fallback)"
                        status_placeholder.success(f"✅ Transcribed via {device_badge} · Language: `{lang}`")
                        
                        n = ingest_documents(whisper_docs, "youtube")
                        status_placeholder.success(f"✅ Indexed **{n} segments** with timestamps.")
                        st.session_state.ingest_log.append({
                            "type": "🎬 YouTube", "source": yt_input.strip(), "chunks": n
                        })
                    else:
                        # Caption-based
                        status_placeholder.info("Fetching captions from YouTube...")
                        transcript_text = get_youtube_transcript(yt_input.strip())
                        lang = "unknown"
                        doc = Document(
                            text=transcript_text,
                            metadata={
                                "source": yt_input.strip(),
                                "type": "youtube_transcript",
                                "method": "captions",
                                "language": lang,
                            }
                        )
                        n = ingest_documents([doc], "youtube")
                        status_placeholder.success(f"✅ Indexed **{n} chunks** via captions.")
                        st.session_state.ingest_log.append({
                            "type": "🎬 YouTube", "source": yt_input.strip(), "chunks": n
                        })
                    st.rerun()
                except ImportError as e:
                    status_placeholder.error(f"❌ Missing dependency: {e}")
                except Exception as e:
                    status_placeholder.error(f"❌ {e}")
        st.markdown('</div>', unsafe_allow_html=True)

    # ──────────────────────────────────────
    # RIGHT: stats + history
    # ──────────────────────────────────────
    with col_right:
        st.markdown("### 📊 Knowledge Base Stats")
        try:
            col_db = get_chroma_collection()
            total_chunks = col_db.count()
            st.metric("Total Chunks Indexed", total_chunks)

            if total_chunks > 0:
                # Peek at stored metadata
                peek = col_db.peek(min(10, total_chunks))
                sources = set()
                for meta in (peek.get("metadatas") or []):
                    if meta:
                        src = meta.get("file_name") or meta.get("source") or meta.get("type", "")
                        if src:
                            sources.add(src)
                if sources:
                    st.markdown(f"**Detected sources ({len(sources)}):**")
                    for s in list(sources)[:8]:
                        st.markdown(f"&nbsp;&nbsp;• `{s}`")

                st.divider()
                if st.button("🗑️ Clear Entire Knowledge Base", type="secondary"):
                    db = chromadb.PersistentClient(path=CHROMA_PATH)
                    db.delete_collection(COLLECTION)
                    st.session_state.ingest_log = []
                    st.success("Knowledge base cleared.")
                    st.rerun()
            else:
                st.info("No content yet. Add documents, URLs, or YouTube videos on the left.")
        except Exception as e:
            st.error(f"Error reading DB: {e}")

        st.divider()
        st.markdown("### 🗂️ Ingestion Log (this session)")
        if st.session_state.ingest_log:
            for entry in reversed(st.session_state.ingest_log):
                badge = entry["type"]
                source = entry["source"]
                chunks = entry["chunks"]
                # Truncate long URLs
                display = source if len(source) <= 40 else source[:37] + "..."
                st.markdown(f"**{badge}** — `{display}`  \n↳ {chunks} chunk(s) added")
                st.markdown("---")
        else:
            st.caption("Nothing ingested yet this session.")
