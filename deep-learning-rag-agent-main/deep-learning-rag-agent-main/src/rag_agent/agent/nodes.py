"""
nodes.py
========
LangGraph node functions for the RAG interview preparation agent.

Each function in this module is a node in the agent state graph.
Nodes receive the current AgentState, perform their operation,
and return a dict of state fields to update.

PEP 8 | OOP | Single Responsibility
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag_agent.agent.prompts import (
    NO_CONTEXT_RESPONSE,
    QUERY_REWRITE_PROMPT,
    SYSTEM_PROMPT,
)
from rag_agent.agent.state import AgentResponse, AgentState, RetrievedChunk
from rag_agent.config import LLMFactory, get_settings
from rag_agent.vectorstore.store import VectorStoreManager


# ---------------------------------------------------------------------------
# Node: Query Rewriter
# ---------------------------------------------------------------------------


def query_rewrite_node(state: AgentState) -> dict:
    """
    Rewrite the user's query to maximise retrieval effectiveness.

    Example
    -------
    Input:  "I'm confused about how LSTMs remember things long-term"
    Output: "LSTM long-term memory cell state forget gate mechanism"
    """
    settings = get_settings()
    llm = LLMFactory(settings).create()

    # Extract the latest human message as the original query
    original_query = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            original_query = msg.content
            break

    if not original_query:
        return {"original_query": "", "rewritten_query": ""}

    try:
        prompt = QUERY_REWRITE_PROMPT.format(original_query=original_query)
        response = llm.invoke([HumanMessage(content=prompt)])
        rewritten = response.content.strip()
    except Exception:
        rewritten = original_query  # Graceful fallback

    return {
        "original_query": original_query,
        "rewritten_query": rewritten,
    }


# ---------------------------------------------------------------------------
# Node: Retriever
# ---------------------------------------------------------------------------


def retrieval_node(state: AgentState) -> dict:
    """
    Retrieve relevant chunks from ChromaDB based on the rewritten query.

    Sets no_context_found=True if no chunks meet the similarity threshold,
    which triggers the hallucination guard in generation_node.
    """
    manager = VectorStoreManager()

    chunks = manager.query(
        query_text=state.get("rewritten_query") or state.get("original_query") or "",
        topic_filter=state.get("topic_filter"),
        difficulty_filter=state.get("difficulty_filter"),
    )

    if not chunks:
        return {"retrieved_chunks": [], "no_context_found": True}

    return {"retrieved_chunks": chunks, "no_context_found": False}


# ---------------------------------------------------------------------------
# Node: Generator
# ---------------------------------------------------------------------------


def generation_node(state: AgentState) -> dict:
    """
    Generate the final response using retrieved chunks as context.

    Implements the hallucination guard: if no_context_found is True,
    returns NO_CONTEXT_RESPONSE immediately without calling the LLM.

    Trims conversation history to the last 6 messages to stay within
    context window limits without requiring tiktoken.
    """
    settings = get_settings()
    llm = LLMFactory(settings).create()

    # ---- Hallucination Guard -----------------------------------------------
    if state.get("no_context_found"):
        response = AgentResponse(
            answer=NO_CONTEXT_RESPONSE,
            sources=[],
            confidence=0.0,
            no_context_found=True,
            rewritten_query=state.get("rewritten_query") or "",
        )
        return {
            "final_response": response,
            "messages": [AIMessage(content=NO_CONTEXT_RESPONSE)],
        }

    # ---- Build Context from Retrieved Chunks --------------------------------
    retrieved_chunks: list[RetrievedChunk] = state.get("retrieved_chunks") or []

    context_parts = []
    citations = []
    for chunk in retrieved_chunks:
        citation = chunk.to_citation()
        citations.append(citation)
        context_parts.append(f"{citation}\n{chunk.chunk_text}")

    context_str = "\n\n".join(context_parts)
    avg_confidence = (
        sum(c.score for c in retrieved_chunks) / len(retrieved_chunks)
        if retrieved_chunks else 0.0
    )

    # ---- Build Message List -------------------------------------------------
    system_msg = SystemMessage(content=SYSTEM_PROMPT)
    context_msg = HumanMessage(
        content=f"Use the following context to answer the question:\n\n{context_str}"
    )

    # Keep last 6 messages of history to stay within token budget
    # (avoids needing tiktoken; simple and safe for the class context)
    history = state.get("messages") or []
    trimmed_history = history[-6:] if len(history) > 6 else history

    user_msg = HumanMessage(content=state.get("original_query") or "")

    messages = [system_msg, context_msg] + list(trimmed_history) + [user_msg]

    # ---- Call LLM -----------------------------------------------------------
    ai_response = llm.invoke(messages)
    answer = ai_response.content.strip()

    response = AgentResponse(
        answer=answer,
        sources=citations,
        confidence=avg_confidence,
        no_context_found=False,
        rewritten_query=state.get("rewritten_query") or "",
    )

    return {
        "final_response": response,
        "messages": [AIMessage(content=answer)],
    }


# ---------------------------------------------------------------------------
# Routing Function
# ---------------------------------------------------------------------------


def should_retry_retrieval(state: AgentState) -> str:
    """
    Conditional edge: route to generation or END based on retrieval result.

    Returns "end" if no relevant chunks were found (hallucination guard),
    "generate" otherwise.
    """
    if state.get("no_context_found"):
        return "end"
    return "generate"
