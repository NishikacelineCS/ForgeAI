"""Agent Chat Streamlit view."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from forgeai.ui.api_client import APIError, ForgeAIAPI, discover_agents


def render_chat_page(api: ForgeAIAPI, agent_root: Path) -> None:
    st.title("Agent Chat")
    st.caption("Choose an existing generated agent and ask it a question.")
    choices = discover_agents(agent_root)
    if not choices:
        st.info(
            "No valid generated agent definitions were found. Complete a factory run "
            "or set FORGEAI_API_DATA_DIR to the API's data directory."
        )
        return

    selected_index = st.selectbox(
        "Generated agent",
        options=range(len(choices)),
        format_func=lambda index: choices[index][0],
        key="chat-agent-selection",
    )
    agent_label, agent = choices[selected_index]
    st.caption(
        f"Tools: {', '.join(agent.get('tools') or []) or 'none'} · "
        f"RAG top-k: {(agent.get('retrieval') or {}).get('top_k', 'unknown')}"
    )

    history_key = f"chat-history-{agent.get('collection_name')}"
    history = st.session_state.setdefault(history_key, [])
    for turn in history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "assistant":
                st.markdown(turn["answer"])
                if turn.get("refusal_reason"):
                    st.caption(f"Refusal: {turn['refusal_reason']}")
                for citation in turn.get("citations") or []:
                    st.caption(f"{citation.get('source')}: “{citation.get('quote')}”")
            else:
                st.markdown(turn["content"])

    prompt = st.chat_input(f"Ask {agent.get('name', agent_label)}")
    if not prompt:
        return
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence and generating a response..."):
            try:
                trace = api.chat(agent, prompt)
            except APIError as exc:
                st.error(str(exc))
                history.pop()
                return
        reply = trace.get("reply") or {}
        st.markdown(reply.get("answer") or "The agent returned an empty answer.")
        if reply.get("refused") and reply.get("refusal_reason"):
            st.caption(f"Refusal: {reply['refusal_reason']}")
        for citation in reply.get("citations") or []:
            st.caption(f"{citation.get('source')}: “{citation.get('quote')}”")
    history.append(
        {
            "role": "assistant",
            "answer": reply.get("answer", ""),
            "refusal_reason": reply.get("refusal_reason"),
            "citations": reply.get("citations") or [],
        }
    )


def default_agent_root() -> Path:
    allowed_roots = os.environ.get("FORGEAI_AGENT_ROOTS", "").strip()
    if allowed_roots:
        first_root = allowed_roots.split(os.pathsep, 1)[0].strip()
        if first_root:
            return Path(first_root)
    configured = os.environ.get("FORGEAI_API_DATA_DIR", "runs/api").strip() or "runs/api"
    return Path(configured)
