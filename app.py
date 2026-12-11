"""Step 5: Streamlit chat UI.   Run:  streamlit run app.py"""
import streamlit as st

import config
from rag import RAGPipeline

st.set_page_config(page_title="Document Q&A", page_icon="📚")
st.title("📚 Document Q&A Assistant")
st.caption(f"Local RAG · model: {config.LLM_MODEL} · embeddings: {config.EMBED_MODEL}")


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


try:
    rag = get_pipeline()
except Exception as e:
    st.error(f"Index not found. Run `python ingest.py` first.\n\n{e}")
    st.stop()

with st.sidebar:
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, config.TOP_K)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def show_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**{s['source']}** · page {s['page']} · similarity {s['score']}")
            st.text(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        tokens, sources = rag.answer_stream(question, k=top_k)
        answer = st.write_stream(tokens)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )