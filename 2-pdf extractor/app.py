"""
app.py - Streamlit Web Application for PDF Document Parser

Run with:
    streamlit run app.py
"""

import os
import sys
import json
import streamlit as st
from sentence_transformers import SentenceTransformer

# Add the current directory to sys.path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doc_parser import DocumentParser

# Page configuration
st.set_page_config(
    page_title="Parse-ly - Strict Document Q&A",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean light-toned editorial styling
st.markdown("""
<style>
    .stApp {
        background-color: #FAF9F6;
        color: #1F2937;
    }
    [data-testid="stSidebar"] {
        background-color: #F3F1EC;
        border-right: 1px solid #E5E2DC;
        color: #1F2937;
    }
    header[data-testid="stHeader"] {
        background-color: #FAF9F6;
    }
    .stButton > button, .stDownloadButton > button {
        background-color: #FFFFFF;
        color: #27272A;
        border: 1px solid #DCD9D0;
        border-radius: 6px;
        font-weight: 500;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #F4F3EE;
        border-color: #C7C3B8;
        color: #18181B;
    }
    [data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 6px;
    }
    [data-testid="stBottom"] {
        background-color: #FAF9F6;
    }
    [data-testid="stChatInput"] {
        background-color: #FFFFFF;
        border: 1px solid #DCD9D0;
        border-radius: 8px;
    }
    .main-title {
        font-size: 2.0rem;
        font-weight: 600;
        color: #18181B;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .sub-title {
        font-size: 0.98rem;
        color: #52525B;
        margin-bottom: 1.25rem;
    }
    .rule-card {
        background: #F4F4F0;
        color: #3F3F46;
        border: 1px solid #E4E4DF;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 1.25rem;
        font-size: 0.9rem;
    }
    .answer-box {
        background-color: #FFFFFF;
        color: #18181B;
        border: 1px solid #E4E4DF;
        border-left: 3px solid #4D7C5D;
        padding: 1.15rem 1.25rem;
        border-radius: 6px;
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
    }
    .rejected-box {
        background-color: #FDF8F6;
        color: #7C2D12;
        border: 1px solid #F3D8CE;
        border-left: 3px solid #B4533C;
        padding: 1.15rem 1.25rem;
        border-radius: 6px;
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
    }
    .page-badge {
        background: #F4F4F0;
        color: #3F3F46;
        border: 1px solid #E4E4DF;
        padding: 2px 9px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .score-badge {
        background: #EEF5F0;
        color: #2F5E41;
        border: 1px solid #CFE2D5;
        padding: 2px 9px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

#to make sure the model is loaded only once and cached for future use, to save space and time
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """Load the SentenceTransformer model once and cache it across reruns."""
    return SentenceTransformer(model_name)


# Initialize session states
#save values across reruns of the app, so that the user doesn't have to re-upload the document or re-enter the query
if "parser" not in st.session_state:
    st.session_state.parser = None
if "current_pdf_name" not in st.session_state:
    st.session_state.current_pdf_name = ""
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "preset_query" not in st.session_state:
    st.session_state.preset_query = ""


# Sidebar
with st.sidebar:
    st.header("Document Settings")

    # Document upload (the sidebar)
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        load_sample = st.button("Use Sample PDF", use_container_width=True)
    with col_btn2:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")
    st.subheader("Strict Grounding Rule")
    threshold = st.slider(
        "Relevance Threshold",
        min_value=0.20,
        max_value=0.65,
        value=0.38,
        step=0.01,
        help="Higher values enforce stricter retrieval. If relevance is below this, the question is strictly rejected."
    )
    #option to switch between using LLM or not, and how many chunks to inspect
    top_k = st.slider("Top Chunks to Inspect", min_value=1, max_value=5, value=3)
    use_llm = st.toggle(
        "Use Gemini LLM (RAG Mode)",
        value=True,
        help="ON: Generates natural answers strictly from retrieved chunks using Gemini. OFF: Shows exact extracted sentences."
    )

    st.markdown("---")
    # Document Stats in Sidebar
    if st.session_state.doc_stats:
        stats = st.session_state.doc_stats
        st.subheader(" Document Info")
        st.write(f"**File:** `{stats['filename']}`")
        st.write(f"**Pages:** {stats['total_pages']}")
        st.write(f"**Total Words:** {stats['total_words']:,}")
        if st.session_state.parser:
            st.write(f"**Chunks Indexed:** {len(st.session_state.parser.chunks)}")

            # Downloads
            chunks_json = json.dumps(st.session_state.parser.chunks, indent=2, ensure_ascii=False)
            st.download_button(
                "Download chunks.json",
                data=chunks_json,
                file_name="chunks.json",
                mime="application/json",
                use_container_width=True
            )
            st.download_button(
                "Download output.txt",
                data=st.session_state.parser.full_text,
                file_name="output.txt",
                mime="text/plain",
                use_container_width=True
            )


# Handle Document Loading
def load_document(source, filename):
    with st.spinner(f"Extracting and indexing '{filename}'..."):
        parser = DocumentParser(threshold=threshold, model=get_embedding_model())
        stats = parser.load_pdf(source, filename=filename)
        if not stats["has_text"]:
            st.error("No text could be extracted from this PDF. It may be an image-only scan.")
            return False
        parser.create_chunks(chunk_size=100, overlap=20)
        parser.build_index()
        st.session_state.parser = parser
        st.session_state.current_pdf_name = filename
        st.session_state.doc_stats = stats
        st.session_state.chat_history = []
        return True


if load_sample:
    sample_path = "sample.pdf" if os.path.exists("sample.pdf") else "2-pdf extractor/sample.pdf"
    if os.path.exists(sample_path):
        load_document(sample_path, "sample.pdf")
        st.rerun()
    else:
        st.error(f"Sample PDF not found at {sample_path}")

#handles new pdf uploads and ensures that the document is reloaded only if a different file is uploaded
elif uploaded_file is not None and (st.session_state.current_pdf_name != uploaded_file.name):
    load_document(uploaded_file.getvalue(), uploaded_file.name)
    st.rerun()

# Default to sample.pdf on initial run if nothing loaded yet
if st.session_state.parser is None:
    sample_path = "sample.pdf" if os.path.exists("sample.pdf") else "2-pdf extractor/sample.pdf"
    if os.path.exists(sample_path):
        load_document(sample_path, "sample.pdf")


# Main Page Header
st.markdown('<div class="main-title">Parse-ly: Grounded PDF Q&A</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Parse documents with PyMuPDF & Sentence Transformers. '
    'Answers are strictly extracted from the uploaded document — zero outside hallucination.</div>',
    unsafe_allow_html=True   #allows streamlit to render HTML content rather than treating it as plain text
)

st.markdown(
    '<div class="rule-card"><b>Strict Grounding Guarantee:</b> '
    'Questions are only answered if matching content is found in the uploaded PDF. '
    'Questions outside the document are strictly rejected.</div>',
    unsafe_allow_html=True
)

if not st.session_state.parser:
    st.info("Please upload a PDF or click 'Use Sample PDF' in the sidebar to get started.")
    st.stop()


# Quick Sample Question Pills
st.write("**Try a test question:**")
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("When was Constituent Assembly formed?", use_container_width=True):
        st.session_state.preset_query = "When was the Constituent Assembly formed?"
with col2:
    if st.button("Who was elected President?", use_container_width=True):
        st.session_state.preset_query = "Who was elected as the President of the Constituent Assembly?"
with col3:
    if st.button("Emergency provisions?", use_container_width=True):
        st.session_state.preset_query = "What are the emergency provisions in the Indian Constitution?"
with col4:
    if st.button("Capital of France? (Out-of-doc)", use_container_width=True):
        st.session_state.preset_query = "What is the capital of France?"


# Question Input Form
query_value = st.session_state.preset_query or ""
st.session_state.preset_query = ""  # Reset after consuming

user_query = st.chat_input("Ask a question about the uploaded document...")

# Handle query from either input or preset button options
active_query = user_query if user_query else (query_value if query_value else None)

#processing the query
if active_query:
    active_query = active_query.strip()
    if active_query:
        with st.spinner("Retrieving answer from PDF..."):
            try:
                result = st.session_state.parser.query(
                    active_query,
                    threshold=threshold,
                    top_k=top_k,
                    use_llm=use_llm
                )
                st.session_state.chat_history.insert(0, result)  #add result to beginning of chat history
            except Exception as e:
                st.error(f"Error generating answer: {e}")


# Display Chat / Answer Stream
if st.session_state.chat_history:
    st.markdown("### Results & Questions")

    for i, res in enumerate(st.session_state.chat_history):
        with st.container():
            st.markdown(f"#### {res['query']}")

            if res["answerable"]:
                # Success Card / what to show if answer is found
                mode_label = "Gemini RAG" if res.get("mode") == "rag_llm" else "Extractive"
                st.markdown(
                    f"""
                    <div class="answer-box">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 0.6rem;">
                            <span class="page-badge">Page {res.get('primary_page', 'N/A')} · {mode_label}</span>
                            <span class="score-badge">Match {res['best_score']:.1%}</span>
                        </div>
                        <div style="font-size: 1.05rem; font-weight: 400; color: #18181B; line-height: 1.6;">
                            {res['answer']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Show extracted key sentences if available
                if res.get("key_sentences"):
                    with st.expander("Extracted key sentences", expanded=False):
                        for sent in res["key_sentences"]:
                            st.markdown(f"- **[Page {sent['page']}]** _{sent['sentence']}_ `(relevance: {sent['score']:.1%})`")

                # Show context passages
                if res.get("top_sources"):
                    with st.expander(f"View context passages ({len(res['top_sources'])} chunks)", expanded=False):
                        for c in res["top_sources"]:
                            st.markdown(f"**Chunk #{c['chunk_id']} — Page {c['page']} (Similarity: {c['score']:.1%})**")
                            st.info(c["text"])

            else:
                # Rejection Card
                if res["best_score"] < res["threshold"]:
                    reason_html = f"<i>Best match score: <b>{res['best_score']:.1%}</b> (below required threshold of <b>{res['threshold']:.1%}</b>). Outside knowledge suppressed.</i>"
                else:
                    reason_html = f"<i>Similarity score: <b>{res['best_score']:.1%}</b> (passed threshold), but the retrieved passages did not contain the answer. Rejected by Gemini grounding check.</i>"

                st.markdown(
                    f"""
                    <div class="rejected-box">
                        <div style="font-size: 1.0rem; font-weight: 600; color: #7C2D12; margin-bottom: 0.35rem;">
                            {res['answer']}
                        </div>
                        <div style="color: #57534E; font-size: 0.92rem;">
                            {res.get('explanation', '')}
                        </div>
                        <div style="margin-top: 0.5rem; font-size: 0.84rem; color: #9A3412;">
                            {reason_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Show retrieved passages if LLM rejected them (helpful for transparency)
                if res.get("top_sources"):
                    with st.expander(f"View checked passages ({len(res['top_sources'])} chunks)", expanded=False):
                        for c in res["top_sources"]:
                            st.markdown(f"**Chunk #{c['chunk_id']} — Page {c['page']} (Similarity: {c['score']:.1%})**")
                            st.info(c["text"])

            st.divider()
else:
    st.write("")
    st.info(" Type a question above or click one of the quick test questions to see the document parser retrieve answers.")
