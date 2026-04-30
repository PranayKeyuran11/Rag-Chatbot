import streamlit as st
import torch
import torch.nn as nn
import faiss
import numpy as np
import pickle
import hashlib
import json
import os
from pathlib import Path
from typing import Optional
import pdfplumber
from groq import Groq

print(torch.__version__)

# ── sentence-transformers for real semantic embeddings ────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    SEMANTIC_EMBED = True
except ImportError:
    _embed_model = None
    SEMANTIC_EMBED = False

# ── Config ────────────────────────────────────────────────────────────────────
CACHE_DIR = Path(".rag_cache")
CACHE_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 5
CHAT_MODEL = "llama-3.1-8b-instant"

# ── Groq client ───────────────────────────────────────────────────────────────
def get_groq_client():
    key = os.environ.get("GROQ_API_KEY", "")
    return Groq(api_key=key) if key else None


# ── Embedding ─────────────────────────────────────────────────────────────────
def embed(text: str) -> np.ndarray:
    if SEMANTIC_EMBED and _embed_model:
        vec = _embed_model.encode(text, normalize_embeddings=True).astype("float32")
    else:
        rng = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32))
        vec = rng.standard_normal(384).astype("float32")
        vec /= np.linalg.norm(vec) + 1e-9
    return vec


# ── Text helpers ──────────────────────────────────────────────────────────────
def doc_hash(content: str) -> str:
    return hashlib.md5(content.encode()).hexdigest()


def chunk_text(text: str, filename: str = "") -> list[dict]:
    """Returns list of {text, source, chunk_id}"""
    words = text.split()
    chunks, i, cid = [], 0, 0
    while i < len(words):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        chunks.append({"text": chunk, "source": filename, "chunk_id": cid})
        i += CHUNK_SIZE - CHUNK_OVERLAP
        cid += 1
    return [c for c in chunks if c["text"].strip()]


def extract_text(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        with pdfplumber.open(uploaded_file) as pdf:
            return "\n".join(p.extract_text() or "" for p in pdf.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


# ── FAISS index (multi-doc aware) ─────────────────────────────────────────────
def build_index(chunks: list[dict], h: str):
    cache_index = CACHE_DIR / f"{h}.index"
    cache_chunks = CACHE_DIR / f"{h}.chunks"
    if cache_index.exists():
        index = faiss.read_index(str(cache_index))
        with open(cache_chunks, "rb") as f:
            chunks = pickle.load(f)
        return index, chunks
    prog = st.progress(0, text="Building semantic index...")
    vecs = []
    for i, c in enumerate(chunks):
        vecs.append(embed(c["text"]))
        prog.progress((i + 1) / len(chunks), text=f"Indexing chunk {i+1}/{len(chunks)}...")
    prog.empty()
    vecs = np.array(vecs, dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(cache_index))
    with open(cache_chunks, "wb") as f:
        pickle.dump(chunks, f)
    return index, chunks


def retrieve(query: str, index, chunks: list[dict], k: int = TOP_K) -> list[dict]:
    qvec = embed(query).reshape(1, -1)
    scores, ids = index.search(qvec, k)
    results = []
    for score, i in zip(scores[0], ids[0]):
        if i < len(chunks):
            c = dict(chunks[i])
            c["score"] = float(score)
            results.append(c)
    return results


# ── Multi-doc session helpers ─────────────────────────────────────────────────
def merge_docs_hash(doc_hashes: list[str]) -> str:
    return hashlib.md5("|".join(sorted(doc_hashes)).encode()).hexdigest()


def build_multi_index(all_chunks: list[dict], combined_hash: str):
    return build_index(all_chunks, combined_hash)


# ── Groq streaming chat ───────────────────────────────────────────────────────
def groq_stream(system: str, messages: list[dict]):
    """Yields text chunks for streaming. Falls back to full response on error."""
    client = get_groq_client()
    if not client:
        yield "❌ Groq API key not set. Paste it in the sidebar."
        return
    try:
        stream = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=1500,
            temperature=0.2,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as e:
        err = str(e)
        if "401" in err or "invalid_api_key" in err.lower():
            yield "❌ Invalid Groq API key."
        elif "decommissioned" in err.lower():
            yield "❌ Model decommissioned. Change CHAT_MODEL in app.py."
        else:
            yield f"❌ Groq error: {err}"


def groq_complete(system: str, messages: list[dict]) -> str:
    """Non-streaming call for summary/concepts."""
    client = get_groq_client()
    if not client:
        return "❌ Groq API key not set."
    try:
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=1500,
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"❌ Groq error: {str(e)}"


# ── RAG core ──────────────────────────────────────────────────────────────────
def build_rag_system_prompt(relevant: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(relevant):
        src = c.get("source", "Document")
        context_parts.append(f"[Source {i+1}: {src}, Chunk #{c.get('chunk_id',0)}]\n{c['text']}")
    context = "\n\n---\n\n".join(context_parts)
    return (
        "You are an expert Knowledge Transfer Assistant. "
        "Answer questions strictly based on the document context provided. "
        "At the end of your answer, always add a 'Sources:' line citing which [Source N] chunks you used. "
        "If the answer is not in the context, say so clearly.\n\n"
        f"DOCUMENT CONTEXT:\n{context}"
    )


def ask_groq_stream(query: str, index, chunks, history: list[dict]):
    """Returns (stream_generator, relevant_chunks, new_history_without_answer)."""
    relevant = retrieve(query, index, chunks)
    system = build_rag_system_prompt(relevant)
    messages = history[-6:] + [{"role": "user", "content": query}]
    return groq_stream(system, messages), relevant


def auto_summarize(chunks: list[dict]) -> str:
    sample = "\n\n".join(c["text"] for c in chunks[:10])
    return groq_complete(
        "You are a document analyst. Provide a concise structured summary with clear sections and bullet points.",
        [{"role": "user", "content": f"Summarize this document:\n\n{sample}"}],
    )


def extract_key_concepts(chunks: list[dict]) -> str:
    sample = "\n\n".join(c["text"] for c in chunks[:8])
    return groq_complete(
        "You are a knowledge extractor. Return a well-organized bullet list of key concepts, terms, definitions, and topics found in the document.",
        [{"role": "user", "content": f"Extract key concepts:\n\n{sample}"}],
    )


def generate_quiz(chunks: list[dict]) -> str:
    sample = "\n\n".join(c["text"] for c in chunks[:8])
    return groq_complete(
        "You are a quiz generator. Create 5 multiple choice questions (A/B/C/D) from the document with answers at the end.",
        [{"role": "user", "content": f"Generate a quiz from this content:\n\n{sample}"}],
    )


# ── Q&A cache ─────────────────────────────────────────────────────────────────
def load_qa_cache(h: str) -> dict:
    path = CACHE_DIR / f"{h}.qa_cache.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save_qa_cache(h: str, cache: dict):
    (CACHE_DIR / f"{h}.qa_cache.json").write_text(json.dumps(cache, indent=2))


def find_cached_answer(query: str, qa_cache: dict, threshold: float = 0.85) -> Optional[str]:
    qn = query.lower().strip()
    for k, v in qa_cache.items():
        if k == qn:
            return v
        q_w, k_w = set(qn.split()), set(k.split())
        if q_w and k_w and len(q_w & k_w) / max(len(q_w), len(k_w)) >= threshold:
            return v
    return None


# ── Chat export ───────────────────────────────────────────────────────────────
def export_chat_md(history: list[dict], doc_names: list[str]) -> str:
    lines = [f"# KnowledgeBot Chat Export\n**Documents:** {', '.join(doc_names)}\n"]
    for m in history:
        role = "**You**" if m["role"] == "user" else "**Bot**"
        lines.append(f"{role}: {m['content']}\n")
    return "\n".join(lines)


# ── Streamlit UI ──────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; background-color: #0d0d0d; color: #e8e4dc; }
.main, .stApp { background: #0d0d0d; }
h1,h2,h3 { font-family: 'Syne', sans-serif; font-weight: 800; }

.hero-title {
    font-family: 'Syne', sans-serif; font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(135deg, #f97316 0%, #facc15 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.1; margin-bottom: 0.2rem;
}
.subtitle { color: #666; font-size: 0.78rem; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 1.2rem; }
.section-header { font-family: 'Syne', sans-serif; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.15em; color: #444; margin: 1rem 0 0.5rem; border-bottom: 1px solid #1e1e1e; padding-bottom: 0.3rem; }

.stat-card { background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 10px; padding: 0.7rem 0.9rem; margin-bottom: 0.5rem; }
.stat-label { color: #555; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.1em; }
.stat-value { color: #facc15; font-family: 'Syne', sans-serif; font-weight: 700; font-size: 1rem; }

.chat-user { background: #1a1a1a; border-left: 3px solid #facc15; padding: 0.75rem 1rem; border-radius: 0 8px 8px 0; margin: 0.6rem 0; font-size: 0.95rem; }
.chat-bot { background: #141414; border-left: 3px solid #f97316; padding: 0.75rem 1rem; border-radius: 0 8px 8px 0; margin: 0.6rem 0; font-size: 0.95rem; line-height: 1.75; }
.cache-badge { background: #1a3a1a; border: 1px solid #2d5a2d; color: #5cb85c; font-size: 0.65rem; padding: 1px 7px; border-radius: 20px; display: inline-block; margin-bottom: 4px; }
.stream-badge { background: #1a2a3a; border: 1px solid #2d4a6a; color: #5ba3cb; font-size: 0.65rem; padding: 1px 7px; border-radius: 20px; display: inline-block; margin-bottom: 4px; }

.source-box { background: #111; border: 1px solid #222; border-radius: 8px; padding: 0.6rem 0.8rem; margin-top: 0.4rem; font-size: 0.78rem; color: #666; }
.source-tag { background: #1e2a1e; color: #6aaa6a; padding: 1px 6px; border-radius: 4px; font-size: 0.7rem; margin-right: 4px; }
.doc-tag { background: #222; border: 1px solid #333; border-radius: 6px; padding: 2px 8px; font-size: 0.72rem; color: #aaa; display: inline-block; margin: 2px; }

.stTextInput > div > div > input { background: #1a1a1a !important; border: 1px solid #2a2a2a !important; color: #e8e4dc !important; border-radius: 8px !important; font-family: 'DM Sans', sans-serif !important; }
.stButton > button { background: #facc15 !important; color: #0d0d0d !important; font-family: 'Syne', sans-serif !important; font-weight: 700 !important; border: none !important; border-radius: 8px !important; transition: all 0.15s !important; }
.stButton > button:hover { background: #fde047 !important; transform: translateY(-1px) !important; }
div[data-testid="stSidebar"] { background: #0e0e0e !important; border-right: 1px solid #1a1a1a !important; }
.stTabs [data-baseweb="tab"] { color: #666 !important; font-family: 'DM Sans', sans-serif !important; }
.stTabs [aria-selected="true"] { color: #facc15 !important; border-bottom-color: #facc15 !important; }
.stExpander { background: #111 !important; border: 1px solid #1e1e1e !important; border-radius: 8px !important; }
</style>
"""


def main():
    st.set_page_config(page_title="KnowledgeBot", page_icon="📚", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    # Session state
    defaults = {
        "docs": {},           # {filename: {hash, chunks}}
        "index": None,
        "all_chunks": [],
        "combined_hash": None,
        "history": [],
        "qa_cache": {},
        "summary": None,
        "concepts": None,
        "quiz": None,
        "embed_mode": "semantic" if SEMANTIC_EMBED else "hash",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<div class="hero-title">Knowledge\nBot</div>', unsafe_allow_html=True)
        st.markdown('<div class="subtitle">Multi-Doc · Semantic RAG · Groq</div>', unsafe_allow_html=True)

        # API Key
        st.markdown('<div class="section-header">Groq API Key</div>', unsafe_allow_html=True)
        key_val = st.text_input("", type="password", placeholder="gsk_...", label_visibility="collapsed",
                                value=os.environ.get("GROQ_API_KEY", ""))
        if key_val:
            os.environ["GROQ_API_KEY"] = key_val
            st.markdown(f'<div class="stat-card" style="border-color:#2d5a2d;"><div class="stat-label">🟢 Groq Connected</div><div class="stat-value" style="font-size:0.82rem;">{CHAT_MODEL}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="stat-card" style="border-color:#5a2d2d;"><div class="stat-label">🔴 No API Key</div><div class="stat-value" style="font-size:0.72rem;color:#e07070;">console.groq.com</div></div>', unsafe_allow_html=True)

        # Embed mode badge
        embed_label = "🧠 Semantic (MiniLM)" if SEMANTIC_EMBED else "🔢 Hash-based"
        embed_color = "#2d4a6a" if SEMANTIC_EMBED else "#3a3a1a"
        st.markdown(f'<div class="stat-card" style="border-color:{embed_color};"><div class="stat-label">Embedding Mode</div><div class="stat-value" style="font-size:0.8rem;">{embed_label}</div></div>', unsafe_allow_html=True)

        # Multi-doc upload
        st.markdown('<div class="section-header">Upload Documents</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader("", type=["pdf", "txt"], accept_multiple_files=True, label_visibility="collapsed")

        if uploaded_files:
            new_files = [f for f in uploaded_files if f.name not in st.session_state.docs]
            if new_files:
                for uf in new_files:
                    with st.spinner(f"Indexing {uf.name}..."):
                        text = extract_text(uf)
                        h = doc_hash(text)
                        chunks = chunk_text(text, uf.name)
                        st.session_state.docs[uf.name] = {"hash": h, "chunks": chunks, "words": len(text.split())}
                # Rebuild combined index
                all_chunks = []
                for d in st.session_state.docs.values():
                    all_chunks.extend(d["chunks"])
                combined_hash = merge_docs_hash([d["hash"] for d in st.session_state.docs.values()])
                with st.spinner("Building combined index..."):
                    index, all_chunks = build_multi_index(all_chunks, combined_hash)
                st.session_state.index = index
                st.session_state.all_chunks = all_chunks
                st.session_state.combined_hash = combined_hash
                st.session_state.qa_cache = load_qa_cache(combined_hash)
                st.session_state.history = []
                st.session_state.summary = None
                st.session_state.concepts = None
                st.session_state.quiz = None
                st.success(f"✓ {len(st.session_state.docs)} document(s) ready!")

        # Loaded docs list
        if st.session_state.docs:
            st.markdown('<div class="section-header">Loaded Documents</div>', unsafe_allow_html=True)
            for fname, info in st.session_state.docs.items():
                st.markdown(f'<div class="stat-card"><div class="stat-label">{fname[:24]}</div><div class="stat-value" style="font-size:0.85rem;">{info["words"]:,} words</div></div>', unsafe_allow_html=True)
            total_chunks = sum(len(d["chunks"]) for d in st.session_state.docs.values())
            st.markdown(f'<div class="stat-card"><div class="stat-label">Total Chunks</div><div class="stat-value">{total_chunks}</div></div>', unsafe_allow_html=True)

            if st.button("🗑 Remove All Docs"):
                for key in ["docs", "index", "all_chunks", "combined_hash", "history", "qa_cache", "summary", "concepts", "quiz"]:
                    st.session_state[key] = {} if key == "docs" else ([] if key in ["all_chunks","history"] else None)
                st.rerun()

        # Session stats
        if st.session_state.history:
            st.markdown('<div class="section-header">Session</div>', unsafe_allow_html=True)
            turns = len(st.session_state.history) // 2
            cached = sum(1 for m in st.session_state.history if m["role"] == "assistant" and m.get("cached"))
            st.markdown(f'<div class="stat-card"><div class="stat-label">Q&A Turns</div><div class="stat-value">{turns}</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="stat-card"><div class="stat-label">Cache Hits</div><div class="stat-value">{cached}</div></div>', unsafe_allow_html=True)

            # Export chat
            if st.button("💾 Export Chat"):
                md = export_chat_md(st.session_state.history, list(st.session_state.docs.keys()))
                st.download_button("📥 Download .md", md, file_name="knowledgebot_chat.md", mime="text/markdown")

            if st.button("🗑 Clear Chat"):
                st.session_state.history = []
                st.rerun()

    # ── Main area ─────────────────────────────────────────────────────────────
    if not st.session_state.index:
        st.markdown("""
        <div style="text-align:center;padding:5rem 2rem;">
            <div style="font-size:4rem;margin-bottom:1rem;">📚</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;color:#e8e4dc;">Upload documents to begin</div>
            <div style="color:#444;margin-top:0.5rem;font-size:0.9rem;">Supports PDF and TXT · Multi-doc · Semantic search · Groq Cloud</div>
        </div>""", unsafe_allow_html=True)
        if not SEMANTIC_EMBED:
            st.info("💡 Install `sentence-transformers` for better retrieval: `pip install sentence-transformers`")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "📋 Summary", "🔑 Key Concepts", "🧪 Quiz"])

    # ── Tab 1: Chat ───────────────────────────────────────────────────────────
    with tab1:
        # Active docs pills
        doc_pills = " ".join(f'<span class="doc-tag">📄 {n}</span>' for n in st.session_state.docs)
        st.markdown(f'<div style="margin-bottom:1rem;">{doc_pills}</div>', unsafe_allow_html=True)

        # Render history
        for msg in st.session_state.history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                badge = '<span class="cache-badge">⚡ From Cache</span><br>' if msg.get("cached") else '<span class="stream-badge">⚡ Streamed</span><br>'
                st.markdown(f'<div class="chat-bot">{badge}🤖 {msg["content"]}</div>', unsafe_allow_html=True)
                # Source citations
                if msg.get("sources"):
                    with st.expander("📎 View Sources", expanded=False):
                        for s in msg["sources"]:
                            st.markdown(f'<div class="source-box"><span class="source-tag">{s["source"]} · chunk #{s["chunk_id"]}</span> score: {s["score"]:.3f}<br><small>{s["text"][:200]}...</small></div>', unsafe_allow_html=True)

        # Input
        col1, col2 = st.columns([5, 1])
        with col1:
            query = st.text_input("", key="query_input", label_visibility="collapsed", placeholder="Ask anything across your documents...")
        with col2:
            send = st.button("Ask →")

        if send and query.strip():
            q = query.strip()
            cached_ans = find_cached_answer(q, st.session_state.qa_cache)
            if cached_ans:
                st.session_state.history.append({"role": "user", "content": q})
                st.session_state.history.append({"role": "assistant", "content": cached_ans, "cached": True, "sources": []})
                st.rerun()
            else:
                st.session_state.history.append({"role": "user", "content": q})
                # Build history without last user msg (already appended)
                hist_for_api = [m for m in st.session_state.history[:-1] if m["role"] in ("user","assistant")]
                hist_clean = [{"role": m["role"], "content": m["content"]} for m in hist_for_api[-6:]]

                relevant = retrieve(q, st.session_state.index, st.session_state.all_chunks)
                system = build_rag_system_prompt(relevant)
                messages = hist_clean + [{"role": "user", "content": q}]

                # Stream response
                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    full = ""
                    for chunk in groq_stream(system, messages):
                        full += chunk
                        placeholder.markdown(f'<div class="chat-bot"><span class="stream-badge">⚡ Streaming</span><br>🤖 {full}▌</div>', unsafe_allow_html=True)
                    placeholder.markdown(f'<div class="chat-bot"><span class="stream-badge">⚡ Streamed</span><br>🤖 {full}</div>', unsafe_allow_html=True)

                st.session_state.history.append({"role": "assistant", "content": full, "cached": False, "sources": relevant})
                st.session_state.qa_cache[q.lower().strip()] = full
                save_qa_cache(st.session_state.combined_hash, st.session_state.qa_cache)
                st.rerun()

    # ── Tab 2: Summary ────────────────────────────────────────────────────────
    with tab2:
        if not st.session_state.summary:
            if st.button("Generate Summary"):
                with st.spinner("Summarizing all documents..."):
                    st.session_state.summary = auto_summarize(st.session_state.all_chunks)
        if st.session_state.summary:
            st.markdown(f'<div class="chat-bot">📋 {st.session_state.summary}</div>', unsafe_allow_html=True)
            st.download_button("📥 Download Summary", st.session_state.summary, file_name="summary.md", mime="text/markdown")

    # ── Tab 3: Key Concepts ───────────────────────────────────────────────────
    with tab3:
        if not st.session_state.concepts:
            if st.button("Extract Key Concepts"):
                with st.spinner("Extracting concepts..."):
                    st.session_state.concepts = extract_key_concepts(st.session_state.all_chunks)
        if st.session_state.concepts:
            st.markdown(f'<div class="chat-bot">🔑 {st.session_state.concepts}</div>', unsafe_allow_html=True)
            st.download_button("📥 Download Concepts", st.session_state.concepts, file_name="concepts.md", mime="text/markdown")

    # ── Tab 4: Quiz ───────────────────────────────────────────────────────────
    with tab4:
        if not st.session_state.quiz:
            if st.button("Generate Quiz"):
                with st.spinner("Generating quiz questions..."):
                    st.session_state.quiz = generate_quiz(st.session_state.all_chunks)
        if st.session_state.quiz:
            st.markdown(f'<div class="chat-bot">🧪 {st.session_state.quiz}</div>', unsafe_allow_html=True)
            st.download_button("📥 Download Quiz", st.session_state.quiz, file_name="quiz.md", mime="text/markdown")


if __name__ == "__main__":
    main()