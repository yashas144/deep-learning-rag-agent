"""
app.py
======
Streamlit user interface for the Deep Learning RAG Interview Prep Agent.

Three-panel layout:
  - Left sidebar : Document ingestion and corpus browser
  - Centre       : Document viewer
  - Right        : Chat interface

Run with:
    uv run streamlit run src/rag_agent/ui/app.py

PEP 8 | OOP | Single Responsibility
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage

from rag_agent.agent.graph import get_compiled_graph
from rag_agent.config import get_settings
from rag_agent.corpus.chunker import DocumentChunker
from rag_agent.vectorstore.store import VectorStoreManager


# ---------------------------------------------------------------------------
# Cached Resources
# ---------------------------------------------------------------------------

@st.cache_resource
def get_vector_store() -> VectorStoreManager:
    """Singleton VectorStoreManager — initialised once per session."""
    return VectorStoreManager()


@st.cache_resource
def get_chunker() -> DocumentChunker:
    """Singleton DocumentChunker."""
    return DocumentChunker()


@st.cache_resource
def get_graph():
    """Singleton compiled LangGraph agent."""
    return get_compiled_graph()


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------

def initialise_session_state() -> None:
    """
    Initialise all st.session_state keys on first run.

    Streamlit reruns the entire script on every user interaction.
    session_state persists data (chat history, document list) across reruns.
    """
    defaults = {
        "chat_history": [],
        "ingested_documents": [],
        "selected_document": None,
        "last_ingestion_result": None,
        "thread_id": "default-session",
        "topic_filter": None,
        "difficulty_filter": None,
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


# ---------------------------------------------------------------------------
# Sidebar — Ingestion Panel
# ---------------------------------------------------------------------------

def render_ingestion_panel(
    store: VectorStoreManager,
    chunker: DocumentChunker,
) -> None:
    """Render the document ingestion panel in the sidebar."""

    st.sidebar.header("📂 Corpus Ingestion")

    uploaded_files = st.sidebar.file_uploader(
        "Upload study materials",
        type=["pdf", "md"],
        accept_multiple_files=True,
        help="Upload .pdf or .md deep learning study files",
    )

    ingest_btn = st.sidebar.button(
        "⬆️ Ingest Documents",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    if ingest_btn and uploaded_files:
        with st.sidebar.status("Ingesting documents…", expanded=True) as status:
            all_chunks = []
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)

                # Save each uploaded file to temp dir
                for uf in uploaded_files:
                    dest = tmp_path / uf.name
                    dest.write_bytes(uf.getbuffer())
                    st.write(f"📄 Chunking `{uf.name}`…")
                    try:
                        chunks = chunker.chunk_file(dest)
                        all_chunks.extend(chunks)
                        st.write(f"  → {len(chunks)} chunks")
                    except Exception as e:
                        st.warning(f"  ⚠️ Could not chunk `{uf.name}`: {e}")

                # Ingest into ChromaDB
                if all_chunks:
                    st.write("💾 Writing to ChromaDB…")
                    result = store.ingest(all_chunks)
                    st.session_state.last_ingestion_result = result
                    st.session_state.ingested_documents = store.list_documents()

                    if result.errors:
                        status.update(label="Ingestion completed with errors", state="error")
                        st.error(
                            f"{result.ingested} chunks added, "
                            f"{result.skipped} duplicates skipped, "
                            f"{len(result.errors)} errors"
                        )
                    elif result.skipped > 0 and result.ingested == 0:
                        status.update(label="All duplicates — nothing new", state="complete")
                        st.warning(
                            f"0 new chunks — {result.skipped} duplicates skipped"
                        )
                    else:
                        status.update(label="Ingestion complete ✅", state="complete")
                        st.success(
                            f"✅ {result.ingested} chunks added, "
                            f"{result.skipped} duplicates skipped"
                        )
                else:
                    status.update(label="No chunks produced", state="error")
                    st.error("No valid chunks produced from the uploaded files.")

    # ---- Ingested documents list ----
    st.sidebar.divider()
    st.sidebar.subheader("📚 Ingested Documents")

    docs = st.session_state.ingested_documents
    if not docs:
        st.sidebar.caption("No documents ingested yet.")
    else:
        for doc in docs:
            col_info, col_del = st.sidebar.columns([4, 1])
            with col_info:
                st.caption(
                    f"**{doc['source']}**  \n"
                    f"`{doc['topic']}` · {doc['chunk_count']} chunks"
                )
            with col_del:
                if st.button("🗑", key=f"del_{doc['source']}", help="Remove"):
                    store.delete_document(doc["source"])
                    st.session_state.ingested_documents = store.list_documents()
                    st.rerun()


def render_corpus_stats(store: VectorStoreManager) -> None:
    """Render a compact corpus health summary in the sidebar."""

    stats = store.get_collection_stats()

    st.sidebar.divider()
    st.sidebar.subheader("📊 Corpus Stats")
    st.sidebar.metric("Total Chunks", stats["total_chunks"])

    if stats["topics"]:
        st.sidebar.caption("Topics: " + ", ".join(stats["topics"]))

    if stats["bonus_topics_present"]:
        st.sidebar.success("✅ Bonus topics present")
    else:
        st.sidebar.info("ℹ️ No bonus topics yet")


# ---------------------------------------------------------------------------
# Centre — Document Viewer
# ---------------------------------------------------------------------------

def render_document_viewer(store: VectorStoreManager) -> None:
    """Render the document viewer in the centre column."""

    st.subheader("📄 Document Viewer")

    docs = st.session_state.ingested_documents

    if not docs:
        st.info("Ingest documents using the sidebar to view content here.")
        return

    # Document selector
    sources = [d["source"] for d in docs]
    selected = st.selectbox(
        "Select document",
        options=sources,
        index=sources.index(st.session_state.selected_document)
        if st.session_state.selected_document in sources
        else 0,
    )
    st.session_state.selected_document = selected

    # Load chunks for selected document
    chunks = store.get_document_chunks(selected)

    st.caption(f"{len(chunks)} chunks from `{selected}`")

    # Scrollable chunk viewer
    with st.container(height=500):
        for i, chunk in enumerate(chunks, 1):
            with st.expander(
                f"Chunk {i} · `{chunk.metadata.type}` · `{chunk.metadata.difficulty}`",
                expanded=False,
            ):
                # Metadata badges
                st.markdown(
                    f"`{chunk.metadata.topic}` &nbsp;·&nbsp; "
                    f"`{chunk.metadata.difficulty}` &nbsp;·&nbsp; "
                    f"`{chunk.metadata.type}`"
                )
                if chunk.metadata.related_topics:
                    st.caption(
                        "Related: " + ", ".join(chunk.metadata.related_topics)
                    )
                st.divider()
                st.write(chunk.chunk_text)
                st.caption(f"ID: `{chunk.chunk_id}`")


# ---------------------------------------------------------------------------
# Right — Chat Interface
# ---------------------------------------------------------------------------

def render_chat_interface(graph) -> None:
    """
    Render the multi-turn chat interface.

    Displays source citations with every response.
    Shows a hallucination guard warning when no relevant context is found.
    """
    st.subheader("💬 Interview Prep Chat")

    # ---- Filters ----
    col_topic, col_diff = st.columns(2)
    with col_topic:
        topic = st.selectbox(
            "Topic filter",
            options=["All", "ANN", "CNN", "RNN", "LSTM", "Seq2Seq", "Autoencoder",
                     "SOM", "BoltzmannMachine", "GAN"],
            index=0,
        )
        st.session_state.topic_filter = None if topic == "All" else topic

    with col_diff:
        difficulty = st.selectbox(
            "Difficulty filter",
            options=["All", "beginner", "intermediate", "advanced"],
            index=0,
        )
        st.session_state.difficulty_filter = None if difficulty == "All" else difficulty

    # ---- Chat history ----
    chat_container = st.container(height=420)
    with chat_container:
        if not st.session_state.chat_history:
            st.caption("Ask a deep learning question to get started.")

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if message.get("no_context_found"):
                    st.warning("⚠️ No relevant content found in corpus.")

                if message.get("sources"):
                    with st.expander("📎 Sources", expanded=False):
                        for source in message["sources"]:
                            st.caption(source)

                if message.get("confidence") is not None:
                    conf = message["confidence"]
                    color = "green" if conf >= 0.6 else "orange" if conf >= 0.4 else "red"
                    st.caption(
                        f"Confidence: :{color}[{conf:.2f}]"
                    )

    # ---- Chat input ----
    query = st.chat_input("Ask about a deep learning topic…")

    if query:
        # Append and show user message immediately
        st.session_state.chat_history.append({"role": "user", "content": query})

        with st.spinner("Thinking…"):
            try:
                graph_input = {
                    "messages": [HumanMessage(content=query)],
                    "topic_filter": st.session_state.topic_filter,
                    "difficulty_filter": st.session_state.difficulty_filter,
                }
                config = {
                    "configurable": {
                        "thread_id": st.session_state.thread_id
                    }
                }
                result = graph.invoke(graph_input, config=config)
                response = result.get("final_response")

                if response:
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                        "no_context_found": response.no_context_found,
                        "confidence": response.confidence,
                    })
                else:
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": "Something went wrong — no response from the agent.",
                        "sources": [],
                        "no_context_found": False,
                        "confidence": 0.0,
                    })

            except Exception as e:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"Error: {e}",
                    "sources": [],
                    "no_context_found": False,
                    "confidence": 0.0,
                })

        st.rerun()

    # ---- Clear chat button ----
    if st.session_state.chat_history:
        if st.button("🗑 Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.thread_id = "default-session"
            st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Application entry point.

    Run with: uv run streamlit run src/rag_agent/ui/app.py
    """
    settings = get_settings()

    st.set_page_config(
        page_title=settings.app_title,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title(f"🧠 {settings.app_title}")
    st.caption(
        "RAG-powered interview preparation · LangChain · LangGraph · ChromaDB"
    )

    initialise_session_state()

    # Load shared backend resources (cached)
    store = get_vector_store()
    chunker = get_chunker()
    graph = get_graph()

    # Refresh document list from ChromaDB on every load
    if not st.session_state.ingested_documents:
        st.session_state.ingested_documents = store.list_documents()

    # Sidebar
    render_ingestion_panel(store, chunker)
    render_corpus_stats(store)

    # Main content — two equal columns
    viewer_col, chat_col = st.columns([1, 1], gap="large")

    with viewer_col:
        render_document_viewer(store)

    with chat_col:
        render_chat_interface(graph)


if __name__ == "__main__":
    main()
