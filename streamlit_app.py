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

from data_analyst_agent.agent import build_graph
from data_analyst_agent.config import load_settings
from data_analyst_agent.data import dataset_stats
from data_analyst_agent.errors import humanize_error
from data_analyst_agent.memory import list_session_ids, open_checkpointer


# --------------------------------------------------------------------------- #
# Cached resources                                                            #
# --------------------------------------------------------------------------- #


@st.cache_resource(show_spinner="Loading agent…")
def _get_graph():
    # Cached. Call `_reload_config()` to drop the cache and pick up new .env values.
    load_settings.cache_clear()
    settings = load_settings()
    cp = open_checkpointer(settings)
    return build_graph(settings, cp), settings


def _reload_config() -> None:
    """Clear cached settings + graph so the next call re-reads .env."""
    _get_graph.clear()
    _get_stats.clear()
    load_settings.cache_clear()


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


def _render_history(graph, thread_id: str, user_id: str) -> None:
    """Replay the persisted message history for this session."""
    cfg = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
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


def _stream_turn(graph, user_input: str, thread_id: str, user_id: str) -> None:
    """Run one user turn and render reasoning steps + final answer live."""
    cfg = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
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

    graph, settings = _get_graph()
    stats = _get_stats()

    # ----- Sidebar: user + session control ----- #
    with st.sidebar:
        st.header("User")
        if "user_id" not in st.session_state:
            st.session_state.user_id = "default"
        new_user = st.text_input(
            "User ID",
            value=st.session_state.user_id,
            help=(
                "Per-user profile (name, role, recurring interests, preferences). "
                "Persists across all sessions for this user — separate from the "
                "session-level conversation history."
            ),
        )
        if new_user and new_user != st.session_state.user_id:
            st.session_state.user_id = new_user
            st.rerun()

        st.divider()
        st.header("Session")
        if "session_id" not in st.session_state:
            st.session_state.session_id = "default"

        current = st.session_state.session_id
        sessions = list_session_ids(settings.checkpoint_db_path)
        # Make sure the active session is always selectable, even if it has
        # no checkpoint rows yet (brand-new conversation).
        options = list(dict.fromkeys([current, *sessions]))

        picked = st.selectbox(
            "Active session",
            options,
            index=options.index(current),
            help=(
                "All sessions persisted to SQLite are listed here, most recent first. "
                "Switching here restores that conversation's history."
            ),
        )
        if picked != current:
            st.session_state.session_id = picked
            st.rerun()

        with st.expander("✨ Create new session"):
            with st.form("new_session_form", clear_on_submit=True):
                typed = st.text_input(
                    "Session ID",
                    placeholder="e.g. refunds-investigation",
                    label_visibility="collapsed",
                )
                if st.form_submit_button("Create", use_container_width=True):
                    name = typed.strip()
                    if name:
                        st.session_state.session_id = name
                        st.rerun()

        if st.button(
            "🔄 Reload config (.env)",
            use_container_width=True,
            help="Re-read .env and rebuild the agent. Use after editing your API key or model names.",
        ):
            _reload_config()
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
    user_id = st.session_state.user_id
    st.caption(f"user: `{user_id}`  ·  session: `{thread_id}`")

    _render_history(graph, thread_id, user_id)

    user_input = st.chat_input("Ask about categories, intents, examples, distributions…")
    if user_input:
        try:
            _stream_turn(graph, user_input, thread_id, user_id)
        except Exception as exc:  # noqa: BLE001
            st.error(humanize_error(exc))


if __name__ == "__main__":
    main()
