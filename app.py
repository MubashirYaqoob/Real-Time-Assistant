import streamlit as st
import tempfile
import os
from rag_pipeline import build_vectorstore, build_rag_chain, ask

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

    :root {
        --bg: #0d0f12;
        --surface: #161921;
        --border: #2a2d35;
        --accent: #00d4aa;
        --accent2: #6c63ff;
        --text: #e8eaf0;
        --muted: #6b7280;
    }

    html, body, [class*="css"] {
        background-color: var(--bg) !important;
        color: var(--text) !important;
        font-family: 'Inter', sans-serif;
    }

    /* ALL inputs — force white text */
    input, textarea,
    .stTextInput input,
    .stTextArea textarea,
    [data-testid="stTextInput"] input,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        background-color: var(--surface) !important;
        border: 1px solid var(--border) !important;
        color: #ffffff !important;
        border-radius: 8px !important;
        caret-color: var(--accent) !important;
    }

    input::placeholder, textarea::placeholder {
        color: var(--muted) !important;
        opacity: 1 !important;
    }

    input:focus, textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(0, 212, 170, 0.15) !important;
        color: #ffffff !important;
    }

    /* Password input */
    input[type="password"] {
        color: #ffffff !important;
        background-color: var(--surface) !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
        color: #0d0f12 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        font-family: 'Space Mono', monospace !important;
        transition: opacity 0.2s;
    }

    .stButton > button:hover { opacity: 0.85; }

    /* Form submit button */
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
        color: #0d0f12 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
    }

    /* Config card */
    .config-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.5rem;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: var(--surface) !important;
        border: 2px dashed var(--border) !important;
        border-radius: 12px !important;
    }

    /* Chat messages */
    .chat-user {
        background: linear-gradient(135deg, #1e2030, #252840);
        border: 1px solid var(--accent2);
        border-radius: 12px 12px 4px 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.95rem;
        color: var(--text);
    }

    .chat-assistant {
        background: linear-gradient(135deg, #0f1f1a, #131f1d);
        border: 1px solid var(--accent);
        border-radius: 12px 12px 12px 4px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.95rem;
        color: var(--text);
    }

    .citation-badge {
        display: inline-block;
        background: rgba(0,212,170,0.15);
        color: var(--accent);
        border: 1px solid rgba(0,212,170,0.3);
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-family: 'Space Mono', monospace;
        margin-top: 0.5rem;
        margin-right: 4px;
    }

    .header-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, var(--accent), var(--accent2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .header-sub {
        color: var(--muted);
        font-size: 0.95rem;
        margin-top: 0.3rem;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(0,212,170,0.1);
        border: 1px solid rgba(0,212,170,0.3);
        border-radius: 20px;
        padding: 6px 14px;
        font-size: 0.82rem;
        color: var(--accent);
        font-family: 'Space Mono', monospace;
    }

    .section-label {
        font-size: 0.78rem;
        font-family: 'Space Mono', monospace;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.4rem;
    }

    .stSpinner > div { border-top-color: var(--accent) !important; }

    hr { border-color: var(--border) !important; }

    /* Hide streamlit chrome */
    #MainMenu, footer, header, [data-testid="collapsedControl"] {
        visibility: hidden !important;
        height: 0 !important;
    }

    /* Remove top padding */
    .block-container {
        padding-top: 2rem !important;
        max-width: 960px !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────
if "chain" not in st.session_state:
    st.session_state.chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# ── HEADER ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="header-title">🧠 DocMind</p>', unsafe_allow_html=True)
st.markdown('<p class="header-sub">Real-time RAG assistant — chat with any PDF using Groq AI</p>', unsafe_allow_html=True)

st.markdown("---")

# ── SETUP ROW — API Key + PDF Upload side by side ─────────────────────────────
col_key, col_pdf, col_btn = st.columns([2, 2, 1])

with col_key:
    st.markdown('<p class="section-label">🔑 Groq API Key</p>', unsafe_allow_html=True)
    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Free key at console.groq.com",
        label_visibility="collapsed",
        key="groq_key_input"
    )
    if not groq_key:
        st.caption("👉 Get free key at [console.groq.com](https://console.groq.com)")

with col_pdf:
    st.markdown('<p class="section-label">📄 PDF Document</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed",
        help="Max recommended: 50 pages"
    )

with col_btn:
    st.markdown('<p class="section-label">&nbsp;</p>', unsafe_allow_html=True)
    process_clicked = st.button(
        "⚡ Process",
        use_container_width=True,
        disabled=not (uploaded_file and groq_key),
        help="Upload a PDF and enter API key first"
    )

# ── PROCESS PDF ────────────────────────────────────────────────────────────────
if process_clicked and uploaded_file and groq_key:
    with st.spinner("Reading & embedding document..."):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            vectorstore = build_vectorstore(tmp_path)
            st.session_state.chain = build_rag_chain(vectorstore, groq_key)
            st.session_state.chat_history = []
            st.session_state.pdf_name = uploaded_file.name
            st.success(f"✅ Ready! Ask me anything about **{uploaded_file.name}**")

        except ValueError as ve:
            st.error(f"📄 PDF Error: {str(ve)}")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

# ── STATUS BAR ─────────────────────────────────────────────────────────────────
if st.session_state.chain and st.session_state.pdf_name:
    scol1, scol2, scol3 = st.columns([3, 1, 1])
    with scol1:
        display_name = st.session_state.pdf_name
        if len(display_name) > 35:
            display_name = display_name[:35] + "..."
        st.markdown(f"""
        <div class="status-pill">● ACTIVE — {display_name}</div>
        """, unsafe_allow_html=True)
    with scol2:
        st.markdown(f"<span style='color:#6b7280; font-size:0.85rem'>💬 {len(st.session_state.chat_history)} messages</span>", unsafe_allow_html=True)
    with scol3:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

st.markdown("---")

# ── CHAT AREA ──────────────────────────────────────────────────────────────────
if not st.session_state.chat_history:
    if st.session_state.chain:
        st.markdown("""
        <div style='text-align:center; padding: 3rem; color: #6b7280;'>
            <div style='font-size:3rem'>💬</div>
            <div style='font-family: Space Mono, monospace; margin-top:1rem; color:#e8eaf0'>
                Document ready. Ask your first question!
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='text-align:center; padding: 3rem; color: #6b7280;'>
            <div style='font-size:3.5rem'>📄</div>
            <div style='font-family: Space Mono, monospace; font-size:1.1rem; margin-top:1rem;
                        background: linear-gradient(135deg, #00d4aa, #6c63ff);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                Enter your API key + Upload a PDF to begin
            </div>
            <div style='margin-top:0.6rem; font-size:0.85rem; color:#6b7280'>
                Your questions stay private — embeddings run locally on your machine
            </div>
        </div>
        """, unsafe_allow_html=True)

# Render chat history
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="chat-user">
            <span style='color:#6b7280; font-size:0.72rem; font-family:Space Mono,monospace'>YOU</span><br>
            {msg["content"]}
        </div>
        """, unsafe_allow_html=True)
    else:
        citations = "".join([
            f'<span class="citation-badge">📄 Page {p}</span>'
            for p in msg.get("pages", [])
        ])
        st.markdown(f"""
        <div class="chat-assistant">
            <span style='color:#00d4aa; font-size:0.72rem; font-family:Space Mono,monospace'>DOCMIND</span><br>
            {msg["content"]}
            <div style='margin-top:0.6rem'>{citations}</div>
        </div>
        """, unsafe_allow_html=True)

# ── INPUT FORM ─────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
with st.form("chat_form", clear_on_submit=True):
    cols = st.columns([8, 1])
    with cols[0]:
        user_input = st.text_input(
            "Ask a question",
            placeholder="What is this document about? Summarize section 3...",
            label_visibility="collapsed",
            disabled=st.session_state.chain is None
        )
    with cols[1]:
        submitted = st.form_submit_button(
            "Send",
            use_container_width=True,
            disabled=st.session_state.chain is None
        )

# ── HANDLE CHAT ────────────────────────────────────────────────────────────────
if submitted and user_input.strip():
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.spinner("Thinking..."):
        try:
            result = ask(st.session_state.chain, user_input)
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result["answer"],
                "pages": result.get("pages", []),
            })
        except Exception as e:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": f"⚠️ Error: {str(e)}",
                "pages": [],
            })

    st.rerun()
