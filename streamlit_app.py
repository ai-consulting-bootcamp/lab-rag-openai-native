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
    :root {
        --cyber-bg: #070b12;
        --cyber-panel: #0d1420;
        --cyber-border: #193247;
        --cyber-cyan: #00f0ff;
        --cyber-magenta: #ff3cac;
        --cyber-text: #d7f9ff;
        --cyber-muted: #7ea6b8;
    }
    .stApp {
        background:
            linear-gradient(rgba(0, 240, 255, .025) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 240, 255, .025) 1px, transparent 1px),
            var(--cyber-bg);
        background-size: 32px 32px;
        color: var(--cyber-text);
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }
    [data-testid="stSidebar"] { background: #080f18; border-right: 1px solid var(--cyber-border); }
    [data-testid="stSidebar"] * { color: var(--cyber-text); }
    h1, h2, h3, label, .stCaption { letter-spacing: .04em; }
    h1, h2, h3 { color: var(--cyber-cyan); text-shadow: 0 0 14px rgba(0, 240, 255, .35); }
    p, span, label { color: var(--cyber-text); }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 1.6rem 1.8rem;
        border: 1px solid var(--cyber-cyan);
        border-radius: 4px;
        background: linear-gradient(120deg, rgba(0, 240, 255, .11), rgba(255, 60, 172, .08));
        box-shadow: 0 0 24px rgba(0, 240, 255, .12), inset 0 0 30px rgba(0, 240, 255, .04);
        margin-bottom: 1.25rem;
    }
    .hero:after {
        content: "SYSTEM // RAG-NODE // ONLINE";
        position: absolute;
        right: 1.5rem;
        bottom: .8rem;
        color: var(--cyber-magenta);
        font: 10px monospace;
        letter-spacing: .15em;
    }
    .hero h1 { margin: 0; font-size: 2rem; color: var(--cyber-cyan); }
    .hero p { margin: .45rem 0 0; color: var(--cyber-muted); }
    .command-deck {
        position: relative;
        height: 190px;
        margin: .8rem 0 1.5rem;
        overflow: hidden;
        border: 1px solid #276078;
        background:
            linear-gradient(90deg, transparent 49.8%, rgba(0, 240, 255, .15) 50%, transparent 50.2%),
            linear-gradient(0deg, transparent 49.8%, rgba(0, 240, 255, .15) 50%, transparent 50.2%),
            radial-gradient(circle at center, rgba(0, 240, 255, .11), transparent 35%),
            #09131f;
        clip-path: polygon(4% 0, 96% 0, 100% 18%, 100% 82%, 96% 100%, 4% 100%, 0 82%, 0 18%);
        box-shadow: inset 0 0 30px rgba(0, 240, 255, .08), 0 0 18px rgba(0, 240, 255, .1);
    }
    .command-deck:before, .command-deck:after {
        content: "";
        position: absolute;
        left: 7%; right: 7%; height: 1px;
        background: linear-gradient(90deg, transparent, var(--cyber-cyan), transparent);
        opacity: .75;
    }
    .command-deck:before { top: 17%; }
    .command-deck:after { bottom: 17%; }
    .radar {
        position: absolute;
        top: 50%; left: 50%;
        width: 112px; height: 112px;
        transform: translate(-50%, -50%);
        border: 1px solid var(--cyber-cyan);
        border-radius: 50%;
        box-shadow: 0 0 18px rgba(0, 240, 255, .35), inset 0 0 18px rgba(0, 240, 255, .12);
    }
    .radar:before, .radar:after {
        content: "";
        position: absolute;
        inset: 13px;
        border: 1px solid rgba(0, 240, 255, .45);
        border-radius: 50%;
    }
    .radar:after { inset: 31px; border-color: rgba(255, 60, 172, .65); }
    .radar-sweep {
        position: absolute;
        inset: 5px;
        border-radius: 50%;
        background: conic-gradient(from 0deg, transparent 0deg, rgba(0, 240, 255, .42) 35deg, transparent 55deg);
        animation: sweep 4s linear infinite;
    }
    .radar-core {
        position: absolute;
        top: 50%; left: 50%;
        width: 9px; height: 9px;
        transform: translate(-50%, -50%);
        border: 2px solid var(--cyber-cyan);
        border-radius: 50%;
        background: var(--cyber-bg);
        box-shadow: 0 0 14px var(--cyber-cyan);
    }
    .deck-label {
        position: absolute;
        color: var(--cyber-muted);
        font: 10px monospace;
        letter-spacing: .14em;
    }
    .deck-label.left { left: 8%; top: 31%; }
    .deck-label.right { right: 8%; top: 31%; text-align: right; }
    .deck-label.bottom { left: 50%; bottom: 8%; transform: translateX(-50%); color: var(--cyber-magenta); }
    .boot-panel {
        display: flex;
        gap: 1.5rem;
        flex-wrap: wrap;
        padding: .7rem 1rem;
        border-top: 1px solid var(--cyber-border);
        border-bottom: 1px solid var(--cyber-border);
        background: rgba(0, 240, 255, .025);
        color: var(--cyber-muted);
        font: 10px monospace;
        letter-spacing: .08em;
        margin-bottom: 1.2rem;
    }
    .boot-panel span:before { content: "▸ "; color: var(--cyber-magenta); }
    .boot-panel .live { color: var(--cyber-cyan); }
    .command-line {
        padding: .7rem 1rem;
        margin: .8rem 0 1.1rem;
        border-left: 2px solid var(--cyber-magenta);
        background: rgba(255, 60, 172, .055);
        color: var(--cyber-magenta);
        font: 11px monospace;
        letter-spacing: .08em;
    }
    .gauge-label { color: var(--cyber-muted); font: .72rem monospace; letter-spacing: .1em; }
    .gauge-track {
        height: 10px;
        margin: .55rem 0 .25rem;
        border: 1px solid #24465c;
        background: #101d2b;
    }
    .gauge-fill {
        height: 100%;
        background: linear-gradient(90deg, var(--cyber-magenta), var(--cyber-cyan));
        box-shadow: 0 0 12px var(--cyber-cyan);
    }
    .gauge-value { color: var(--cyber-cyan); font: 1.15rem monospace; }
    .console-title {
        color: var(--cyber-cyan);
        font: 1rem monospace;
        letter-spacing: .12em;
        text-shadow: 0 0 10px rgba(0, 240, 255, .4);
        margin-bottom: 1rem;
    }
    .console-status {
        padding: .75rem;
        border: 1px solid #155c50;
        border-left: 3px solid #00e6a8;
        background: rgba(0, 230, 168, .08);
        color: #00e6a8;
        font: .78rem monospace;
        letter-spacing: .07em;
    }
    .console-section {
        color: var(--cyber-muted);
        font: .68rem monospace;
        letter-spacing: .14em;
        margin: .9rem 0 .45rem;
    }
    .console-source {
        padding: .75rem;
        border: 1px solid var(--cyber-border);
        border-left: 3px solid var(--cyber-magenta);
        background: rgba(13, 20, 32, .9);
        color: var(--cyber-text);
        font: .78rem monospace;
        line-height: 1.45;
    }
    .console-note {
        padding: .75rem;
        border: 1px solid #2a3a55;
        background: rgba(25, 40, 63, .72);
        color: var(--cyber-muted);
        font: .75rem monospace;
        line-height: 1.45;
    }
    @keyframes sweep { to { transform: rotate(360deg); } }
    @media (prefers-reduced-motion: reduce) { .radar-sweep { animation: none; } }
    .metric-card {
        padding: 1rem;
        border: 1px solid var(--cyber-border);
        border-left: 3px solid var(--cyber-magenta);
        border-radius: 3px;
        background: var(--cyber-panel);
        min-height: 90px;
        box-shadow: 0 0 14px rgba(255, 60, 172, .08);
    }
    .metric-label { color: var(--cyber-muted); font: .75rem monospace; text-transform: uppercase; }
    .metric-value { color: var(--cyber-cyan); font: 1.35rem monospace; font-weight: 700; }
    .hud-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: .7rem;
        margin: .8rem 0 1.5rem;
    }
    .hud-cell {
        padding: .75rem .9rem;
        border: 1px solid var(--cyber-border);
        background: rgba(13, 20, 32, .78);
        position: relative;
    }
    .hud-cell:before { content: "◈"; color: var(--cyber-magenta); margin-right: .45rem; }
    .hud-label { color: var(--cyber-muted); font: .68rem monospace; letter-spacing: .12em; }
    .hud-value { color: var(--cyber-cyan); font: .95rem monospace; display: block; margin-top: .25rem; }
    .signal-track {
        height: 6px;
        margin-top: .65rem;
        background: #162536;
        border: 1px solid #24465c;
    }
    .signal-fill {
        height: 100%;
        background: linear-gradient(90deg, var(--cyber-magenta), var(--cyber-cyan));
        box-shadow: 0 0 9px var(--cyber-cyan);
    }
    .evidence-card {
        padding: 1rem 1.1rem;
        border: 1px solid var(--cyber-border);
        border-left: 4px solid var(--cyber-cyan);
        border-radius: 3px;
        margin: .6rem 0;
        background: rgba(13, 20, 32, .92);
        color: var(--cyber-text);
        font-family: monospace;
        line-height: 1.55;
        box-shadow: 0 0 12px rgba(0, 240, 255, .06);
    }
    .evidence-meta { color: var(--cyber-muted); font-size: .8rem; margin-bottom: .45rem; }
    .stTextArea textarea, .stTextInput input {
        background: #080f18 !important;
        color: var(--cyber-cyan) !important;
        border: 1px solid var(--cyber-border) !important;
        border-radius: 3px !important;
        font-family: monospace !important;
    }
    .stButton button[kind="primary"] {
        background: transparent;
        color: var(--cyber-cyan);
        border: 1px solid var(--cyber-cyan);
        border-radius: 3px;
        box-shadow: 0 0 12px rgba(0, 240, 255, .2);
        font-family: monospace;
        letter-spacing: .04em;
    }
    .stButton button[kind="primary"]:hover {
        color: #071018;
        background: var(--cyber-cyan);
        box-shadow: 0 0 22px rgba(0, 240, 255, .55);
    }
    code, .stCode { color: var(--cyber-magenta) !important; }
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

st.markdown(
    """
    <div class="boot-panel">
        <span class="live">VECTOR CORE INITIALIZED</span>
        <span class="live">SOURCE TRACE READY</span>
        <span>SEMANTIC CHANNEL: OPEN</span>
        <span>GUARDRAIL: CONTEXT ONLY</span>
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

st.markdown(
    """
    <div class="command-deck" aria-hidden="true">
        <span class="deck-label left">PRIMARY SCAN // SEMANTIC FIELD</span>
        <span class="deck-label right">SIGNAL VECTOR // ACTIVE</span>
        <div class="radar"><div class="radar-sweep"></div><div class="radar-core"></div></div>
        <span class="deck-label bottom">◈ RAG CORE · TRACE CHANNEL OPEN ◈</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hud-strip">
        <div class="hud-cell"><span class="hud-label">CORE STATUS</span>
            <span class="hud-value">● ONLINE</span></div>
        <div class="hud-cell"><span class="hud-label">SOURCE NODES</span>
            <span class="hud-value">01 DOCUMENT</span></div>
        <div class="hud-cell"><span class="hud-label">VECTOR MEMORY</span>
            <span class="hud-value">{len(embedded_chunks)} CHUNKS</span></div>
        <div class="hud-cell"><span class="hud-label">EMBEDDING MODEL</span>
            <span class="hud-value">1536-D VECTOR</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="console-title">// CONTROL CONSOLE</div>', unsafe_allow_html=True)
    st.markdown('<div class="console-status">● RAG PIPELINE READY<br>● TRACE CHANNEL OPEN</div>', unsafe_allow_html=True)
    st.markdown('<div class="console-section">SOURCE MATRIX</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="console-source">'
        'ETHICS GUIDELINES FOR<br>TRUSTWORTHY AI<br><br>'
        f'<span style="color:#00f0ff">{len(embedded_chunks)} CHUNKS</span> · '
        '<span style="color:#ff3cac">01 PDF NODE</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown('<div class="console-section">RETRIEVAL DEPTH</div>', unsafe_allow_html=True)
    top_k = st.slider("Evidence chunks", min_value=1, max_value=5, value=3)
    st.caption("Increase depth for broader signal capture.")
    st.divider()
    st.markdown('<div class="console-section">GROUNDING PROTOCOL</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="console-note">'
        'CONTEXT-ONLY RESPONSE MODE ACTIVE.<br><br>'
        'Unsupported claims should resolve to: '
        '<span style="color:#00f0ff">I DON\'T KNOW.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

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

    st.markdown(
        f'<div class="command-line">&gt; QUERY RECEIVED · '
        f'&gt; SEARCHING SEMANTIC FIELD · '
        f'&gt; {len(evidence)} EVIDENCE PACKETS FOUND</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    answer_column, stats_column = st.columns([3, 1])
    with answer_column:
        st.subheader("Synthesis output")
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
        signal_percent = max(0, min(100, int(best_score * 100)))
        st.markdown(
            f'<div class="gauge-label">RETRIEVAL SIGNAL</div>'
            f'<div class="gauge-track"><div class="gauge-fill" '
            f'style="width:{signal_percent}%"></div></div>'
            f'<div class="gauge-value">{signal_percent}% MATCH</div>',
            unsafe_allow_html=True,
        )

    st.subheader("Evidence packets")
    st.caption("The passages below are the source material supplied to the language model.")
    for rank, item in enumerate(evidence, start=1):
        score = item["similarity"]
        signal_width = max(0, min(100, int(score * 100)))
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
            f'<div class="signal-track"><div class="signal-fill" '
            f'style="width:{signal_width}%"></div></div>'
            f'{html.escape(item["text"][:1200])}</div>',
            unsafe_allow_html=True,
        )
else:
    st.info("Enter a question and select the button above to inspect the answer and evidence.")
