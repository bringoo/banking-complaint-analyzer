import os, time
from pathlib import Path
import hashlib
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY,  OPENAI_MODEL
from rag_part import load_and_chunk_pdfs, build_vectorstore
from agents_ai import build_graph, run_workflow

load_dotenv()

DEFAULT_DIR = Path(r"D:\Nageen\AI Enginnering Course\BCA\Bnaking Complaint Analyzer\Policy_doc")
UPLOAD_DIR = Path(r"D:\Nageen\AI Enginnering Course\BCA\Bnaking Complaint Analyzer\uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Banking Complaint Analyzer", layout="wide")



st.markdown("""
<style>
html, body, [class*="css"]  { font-family: 'Segoe UI', sans-serif; }
.stApp { background-color: #f5f7fa; }

section[data-testid="stSidebar"] {
    background-color: #1f2a44;
}

/* Sidebar text only */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #ffffff !important;
}
div.stButton > button {
    background-color: #2b3a67;
    color: white;
    border-radius: 10px;
    border: none;
    height: 3em;
    font-weight: 600;
}
div.stButton > button:hover {
    background-color: #3f4f8c;
    color: white;
}

[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 10px;
}
[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-user"]) {
    background-color: #e3f2fd;
}
[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]) {
    background-color: #ffffff;
    border: 1px solid #e0e0e0;
}

button[role="tab"] { font-weight: 650; font-size: 15px; }
.stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; padding: 12px 0 6px 0;">
  <h1 style="margin:0;"> Banking Complaint Analyzer</h1>
  <h2> Powered by RAG + Agentic AI<h2>
  <div style="color:#555; font-size:16px; margin-top:6px;">
    RAG + Agentic Workflow (LangGraph) • Policy-Grounded Answers with Citations
  </div>
</div>
<hr style="margin-top:10px; margin-bottom:18px;">
""", unsafe_allow_html=True)

# -------------------- Session State --------------------
if "run_id" not in st.session_state:
    st.session_state.run_id = str(int(time.time()))
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "graph_app" not in st.session_state:
    st.session_state.graph_app = None
if "kb_docs" not in st.session_state:
    st.session_state.kb_docs = []
if "kb_fingerprint" not in st.session_state:
    st.session_state.kb_fingerprint = None

if "chat_complaint" not in st.session_state:
    st.session_state.chat_complaint = []
if "chat_policy" not in st.session_state:
    st.session_state.chat_policy = []

# -------------------- Sidebar (Knowledge Base) --------------------
with st.sidebar:
    st.markdown("## 📚 Knowledge Base")
    st.caption("Default SAMA Pds is upload automatically, user can upload more document and rebuild knowledge base.")

    st.markdown("---")
    st.markdown("### ⚙️ Model & Retrieval")
    model = st.text_input("Model", value=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    temp = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)
    top_k = st.slider("Top-K retrieval", 2, 8, 4, 1)

    st.markdown("### 🧩 Chunking")
    chunk_size = st.slider("Chunk size", 600, 2500, 1200, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 600, 150, 25)

    st.markdown("---")
    st.markdown("### 📂 Documents")
    use_defaults = st.checkbox("Use PDFs from Default Folder", value=True)
    st.caption(f"Default Folder:\n{DEFAULT_DIR}")

    uploaded_files = st.file_uploader(
        "Upload additional PDFs (optional)",
        type=["pdf"],
        accept_multiple_files=True
    )

    def save_uploads(files):
        paths = []
        for f in files:
            out_path = UPLOAD_DIR / f"{st.session_state.run_id}_{f.name}"
            with open(out_path, "wb") as out:
                out.write(f.read())
            paths.append(str(out_path))
        return paths

    def file_fingerprint(paths):
        h = hashlib.sha256()
        for p in sorted(paths):
            pp = Path(p)
            try:
                stat = pp.stat()
                h.update(pp.name.encode("utf-8"))
                h.update(str(stat.st_size).encode("utf-8"))
                h.update(str(int(stat.st_mtime)).encode("utf-8"))
            except Exception:
                h.update(str(pp).encode("utf-8"))
        return h.hexdigest()

    def make_kb_fingerprint(pdf_paths):
        base = f"{file_fingerprint(pdf_paths)}|chunk={chunk_size}|overlap={chunk_overlap}"
        return hashlib.sha256(base.encode("utf-8")).hexdigest()

    def build_kb(pdf_paths):
        chunks = load_and_chunk_pdfs(pdf_paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        vs = build_vectorstore(chunks)
        st.session_state.vectorstore = vs

        llm = ChatOpenAI(model=model, temperature=temp, api_key=OPENAI_API_KEY)
        st.session_state.graph_app = build_graph(llm, vs, top_k=top_k)

        st.session_state.kb_docs = [Path(p).name for p in pdf_paths]
        st.session_state.kb_fingerprint = make_kb_fingerprint(pdf_paths)

    def ensure_default_kb_built():
        if not use_defaults:
            return

        default_pdfs = [str(p) for p in DEFAULT_DIR.glob("*.pdf")]
        if not default_pdfs:
            st.warning("No PDFs found in default folder.")
            return

        desired_fp = make_kb_fingerprint(default_pdfs)
        if st.session_state.graph_app is not None and st.session_state.kb_fingerprint == desired_fp:
            return

        with st.spinner("Auto-building KB from default PDFs..."):
            build_kb(default_pdfs)

    # ✅ Auto-build KB once on app load (from default folder)
    ensure_default_kb_built()

    st.markdown("---")
    if st.session_state.graph_app is not None:
        st.success("✅ KB Ready")
        if st.session_state.kb_docs:
            st.caption("Indexed PDFs:")
            st.write(", ".join(st.session_state.kb_docs))
    else:
        st.warning("⚠️ KB Not Ready")

    if uploaded_files:
        st.info("New PDFs selected. Click **Rebuild KB** to include them.")

    if st.button("🔁 Rebuild KB", type="primary", use_container_width=True):
        pdf_paths = []
        if use_defaults:
            pdf_paths += [str(p) for p in DEFAULT_DIR.glob("*.pdf")]
        if uploaded_files:
            pdf_paths += save_uploads(uploaded_files)

        if not pdf_paths:
            st.error("No PDFs found/selected.")
        else:
            desired_fp = make_kb_fingerprint(pdf_paths)
            if st.session_state.kb_fingerprint == desired_fp:
                st.info("KB already up-to-date. No rebuild needed.")
            else:
                with st.spinner("Rebuilding KB (chunking + embeddings + FAISS)..."):
                    build_kb(pdf_paths)
                st.success(f"KB rebuilt with {len(pdf_paths)} PDF(s).")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🧹 Clear Complaint Chat", use_container_width=True):
            st.session_state.chat_complaint = []
            st.rerun()
    with c2:
        if st.button("🧹 Clear Policy Chat", use_container_width=True):
            st.session_state.chat_policy = []
            st.rerun()

# -------------------- Main Area (Two Chatbot Tabs) --------------------
tab1, tab2 = st.tabs(["📝 Complaint Analyzer", "📚 Policy Chat (RAG)"])

with tab1:
    st.subheader("📝 Complaint Analyzer")
    st.caption("Paste complaint → agents classify + retrieve relevant policy chunks → respond with citations.")

    complaint_text = st.text_area(
    "Customer complaint",
    height=160,
    placeholder="Example: My card was charged twice and the bank is not refunding me...",
    key="complaint_text"
)

    if st.button("📝 Analyze Complaint", use_container_width=True, key="btn_analyze"):
        if st.session_state.graph_app is None:
            st.error("Knowledge base not ready. Enable default PDFs or upload and rebuild KB.")
        elif not complaint_text.strip():
            st.warning("Please paste a complaint.")
        else:
            # Use complaint as query to retrieve relevant policy evidence
            result = run_workflow(
                st.session_state.graph_app,
                complaint_text.strip(),
                complaint_text.strip()
            )
            st.session_state.chat_complaint.append(("user", complaint_text.strip()))
            st.session_state.chat_complaint.append(("assistant", result["final_markdown"]))
            st.rerun()

    st.divider()
    for role, msg in st.session_state.chat_complaint:
        with st.chat_message(role):
            st.markdown(msg)

with tab2:
    st.subheader("📚 Policy Chat (RAG)")
    st.caption("Ask a direct policy question → RAG retrieves from PDFs → answer with citations.")

    policy_q = st.text_input(
    "Ask policy question",
    placeholder="What does policy say about complaint escalation timelines?",
    key="policy_q"
)

    if st.button("📚 Ask Policy", use_container_width=True, key="btn_policy"):
    
        if st.session_state.graph_app is None:
            st.error("Knowledge base not ready. Enable default PDFs or upload and rebuild KB.")
        elif not policy_q.strip():
            st.warning("Please type a policy question.")
        else:
            # ✅ complaint context removed
            result = run_workflow(
                st.session_state.graph_app,
                "",
                policy_q.strip()
            )
            st.session_state.chat_policy.append(("user", policy_q.strip()))
            st.session_state.chat_policy.append(("assistant", result["final_markdown"]))
            st.rerun()

    st.divider()
    for role, msg in st.session_state.chat_policy:
        with st.chat_message(role):
            st.markdown(msg)