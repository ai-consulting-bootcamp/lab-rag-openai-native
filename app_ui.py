import streamlit as st
from rag_openai_native import ask_rag, get_cached_chunks_and_embeddings

st.set_page_config(page_title="RAG Source Inspector", layout="wide")
st.title("Native RAG — Source & Grounding Inspector")

top_k = st.sidebar.slider("Top-K Sources", min_value=1, max_value=6, value=4)
if "history" not in st.session_state:
    st.session_state.history = []

chunks, embeddings, _ = get_cached_chunks_and_embeddings("source.txt")
question = st.text_input("Ask a question about source.txt:")

if st.button("Run Query") and question.strip():
    res = ask_rag(
        question.strip(),
        chunks,
        embeddings,
        history=st.session_state.history,
        top_k=top_k,
    )
    st.subheader("Answer")
    st.write(res["answer"])
    st.caption(f"Standalone query used for retrieval: `{res['standalone_question']}`")

    st.subheader("Retrieved Source Evidence")
    for idx, ev in enumerate(res["evidence"], start=1):
        with st.expander(
            f"Source {idx} | Chunk #{ev['index']} | Rerank: {ev.get('rerank_score', 0):.4f}"
        ):
            st.write(ev["chunk"])