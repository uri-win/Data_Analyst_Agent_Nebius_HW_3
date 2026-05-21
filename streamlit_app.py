"""Streamlit chat UI for the data-analyst agent.

Run with::

    uv run streamlit run streamlit_app.py

Same agent, same tools, same persistent memory as the CLI — just a web UI.
The sidebar lets you switch between conversation sessions; each turn shows
the router decision, every tool call + observation, and the final answer.
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from data_analyst_agent.agent import build_graph, open_checkpointer
from data_analyst_agent.config import load_settings
from data_analyst_agent.data import dataset_stats


# --------------------------------------------------------------------------- #
# Cached resources                                                            #
# --------------------------------------------------------------------------- #


@st.cache_resource(show_spinner="Loading agent…")
def _get_graph():
    settings = load_settings()
    cp = open_checkpointer(settings)
    return build_graph(settings, cp), settings


@st.cache_resource(show_spinner="Loading dataset…")
def _get_stats() -> dict[str, int]:
    return dataset_stats()


# --------------------------------------------------------------------------- #
# Rendering helpers                                                           #
# --------------------------------------------------------------------------- #


def _format_tool_args(args: dict[str, Any] | None) -> str:
    if not args:
        return "()"
    try:
        return "(" + ", ".join(
            f"{k}={json.dumps(v, default=str)}" for k, v in args.items()
        ) + ")"
    except TypeError:
        return f"({args!r})"


def _render_history(graph, thread_id: str) -> None:
    """Replay the persisted message history for this session."""
    cfg = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(cfg)
    msgs = snapshot.values.get("messages", []) if snapshot and snapshot.values else []
    for m in msgs:
        if isinstance(m, HumanMessage):
            with st.chat_message("user"):
                st.markdown(m.content)
        elif isinstance(m, AIMessage):
            if m.tool_calls:
                with st.chat_message("assistant"):
                    for call in m.tool_calls:
                        st.markdown(
                            f"🔧 **{call['name']}**`{_format_tool_args(call.get('args'))}`"
                        )
            elif m.content:
                with st.chat_message("assistant"):
                    st.markdown(m.content)
        elif isinstance(m, ToolMessage):
            with st.chat_message("assistant"):
                with st.expander(f"📊 {m.name} result", expanded=False):
                    st.code(str(m.content), language="json")


def _stream_turn(graph, user_input: str, thread_id: str) -> None:
    """Run one user turn and render reasoning steps + final answer live."""
    cfg = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "iterations": 0,
        "route": None,
    }

    # Echo the user message immediately.
    with st.chat_message("user"):
        st.markdown(user_input)

    assistant_container = st.chat_message("assistant")
    route_placeholder = assistant_container.empty()
    body_container = assistant_container.container()

    rendered = 0
    final_text: str | None = None
    route_shown = False

    with st.spinner("Thinking…"):
        for chunk in graph.stream(initial_state, config=cfg, stream_mode="values"):
            if not route_shown and chunk.get("route"):
                route_placeholder.caption(f"router: **{chunk['route']}**")
                route_shown = True

            msgs = chunk.get("messages", [])
            # `stream_mode="values"` yields the *full* message list each step,
            # so dedupe by position rather than by message identity (LangGraph
            # may hand back new instances of the same logical message).
            for m in msgs[rendered:]:
                if isinstance(m, HumanMessage):
                    continue
                if isinstance(m, AIMessage):
                    if m.tool_calls:
                        for call in m.tool_calls:
                            body_container.markdown(
                                f"🔧 **{call['name']}**`{_format_tool_args(call.get('args'))}`"
                            )
                    elif m.content:
                        final_text = str(m.content)
                elif isinstance(m, ToolMessage):
                    with body_container.expander(
                        f"📊 {m.name} result", expanded=False
                    ):
                        st.code(str(m.content), language="json")
            rendered = len(msgs)

    if final_text is not None:
        body_container.markdown(final_text)


# --------------------------------------------------------------------------- #
# App                                                                         #
# --------------------------------------------------------------------------- #


def main() -> None:
    st.set_page_config(page_title="Bitext Data Analyst", page_icon="📊", layout="wide")
    st.title("📊 Bitext Data Analyst")

    graph, _settings = _get_graph()
    stats = _get_stats()

    # ----- Sidebar: session control ----- #
    with st.sidebar:
        st.header("Session")
        if "session_id" not in st.session_state:
            st.session_state.session_id = "default"

        new_id = st.text_input(
            "Session ID",
            value=st.session_state.session_id,
            help=(
                "Conversations are keyed by this id. Using the same id later "
                "resumes the same conversation from SQLite."
            ),
        )
        if new_id and new_id != st.session_state.session_id:
            st.session_state.session_id = new_id
            st.rerun()

        if st.button("➕ New conversation", use_container_width=True):
            # Suggest a fresh id by incrementing a counter.
            counter = st.session_state.get("_new_counter", 0) + 1
            st.session_state._new_counter = counter
            st.session_state.session_id = f"session-{counter}"
            st.rerun()

        st.divider()
        st.subheader("Dataset")
        st.metric("Rows", f"{stats['rows']:,}")
        st.metric("Categories", stats["categories"])
        st.metric("Intents", stats["intents"])

        st.divider()
        st.caption(
            "Type a question about the Bitext customer-support dataset. "
            "The agent will pick from six tools and reason in multiple steps. "
            "Out-of-scope questions are politely declined."
        )

    # ----- Main panel: chat ----- #
    thread_id = st.session_state.session_id
    st.caption(f"session: `{thread_id}`")

    _render_history(graph, thread_id)

    user_input = st.chat_input("Ask about categories, intents, examples, distributions…")
    if user_input:
        try:
            _stream_turn(graph, user_input, thread_id)
        except Exception as exc:  # noqa: BLE001
            st.error(f"error: {exc}")


if __name__ == "__main__":
    main()
