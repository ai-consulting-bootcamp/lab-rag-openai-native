"""Document-intelligence workspace for the OpenAI-native RAG pipeline."""

import html
from pathlib import Path

import streamlit as st

from rag_openai_native import load_embeddings, rag_query


EMBEDDINGS_PATH = Path(__file__).parent / "data" / "chunk_embeddings.json"


st.set_page_config(
    page_title="Trustworthy AI RAG",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 1.5rem 1.75rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #102a43 0%, #1f4e79 100%);
        color: white;
        margin-bottom: 1.25rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: .45rem 0 0; color: #d9eaf7; }
    .metric-card {
        padding: 1rem;
        border: 1px solid #d9e2ec;
        border-radius: 12px;
        background: #f8fafc;
        min-height: 90px;
    }
    .metric-label { color: #627d98; font-size: .8rem; text-transform: uppercase; }
    .metric-value { color: #102a43; font-size: 1.35rem; font-weight: 700; }
    .evidence-card {
        padding: 1rem 1.1rem;
        border: 1px solid #d9e2ec;
        border-left: 5px solid #2f80ed;
        border-radius: 10px;
        margin: .6rem 0;
        background: white;
    }
    .evidence-meta { color: #486581; font-size: .85rem; margin-bottom: .45rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>Trustworthy AI · Document Intelligence</h1>
        <p>Ask questions, inspect semantic retrieval, and trace each answer back to the source PDF.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_embedded_chunks() -> list[dict]:
    return load_embeddings(EMBEDDINGS_PATH)


if not EMBEDDINGS_PATH.exists():
    st.error("Embedding data was not found. Run `python rag_openai_native.py` first.")
    st.stop()

embedded_chunks = get_embedded_chunks()

with st.sidebar:
    st.header("Workspace")
    st.success("RAG pipeline ready")
    st.caption("Source document")
    st.code("Ethics Guidelines for Trustworthy AI", language=None)
    st.caption(f"{len(embedded_chunks)} embedded chunks · 1 source PDF")
    st.divider()
    st.subheader("Retrieval settings")
    top_k = st.slider("Evidence chunks", min_value=1, max_value=5, value=3)
    st.caption("Higher values provide more context but may introduce less relevant passages.")
    st.divider()
    st.caption("Grounding rule")
    st.info("Answers are generated only from the retrieved document context.")

question = st.text_area(
    "Your question",
    value="What makes an AI system trustworthy?",
    height=90,
    placeholder="Ask something about the source document...",
)

ask = st.button("🔎  Retrieve evidence and answer", type="primary", use_container_width=True)

if ask and question.strip():
    with st.spinner("Retrieving evidence and generating an answer..."):
        answer, evidence = rag_query(question.strip(), embedded_chunks, k=top_k)

    st.divider()
    answer_column, stats_column = st.columns([3, 1])
    with answer_column:
        st.subheader("Grounded answer")
        st.write(answer)
    with stats_column:
        best_score = evidence[0]["similarity"] if evidence else 0
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Best match</div>'
            f'<div class="metric-value">{best_score:.3f}</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Evidence shown</div>'
            f'<div class="metric-value">{len(evidence)} chunks</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Retrieved evidence")
    st.caption("The passages below are the source material supplied to the language model.")
    for rank, item in enumerate(evidence, start=1):
        score = item["similarity"]
        if score >= 0.75:
            color = "#198754"
            strength = "Strong match"
        elif score >= 0.60:
            color = "#d97706"
            strength = "Relevant match"
        else:
            color = "#c2410c"
            strength = "Weak match"

        st.markdown(
            f'<div class="evidence-card" style="border-left-color: {color}">'
            f'<div class="evidence-meta"><b>#{rank}</b> · Page {item["page"]} · '
            f'<span style="color:{color}"><b>{strength}</b></span> · '
            f'Similarity {score:.4f}</div>'
            f'{html.escape(item["text"][:1200])}</div>',
            unsafe_allow_html=True,
        )
else:
    st.info("Enter a question and select the button above to inspect the answer and evidence.")
