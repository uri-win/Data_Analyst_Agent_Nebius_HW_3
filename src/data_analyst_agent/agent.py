"""LangGraph state machine for the data-analyst agent.

Graph shape::

    START → router ─┬─► out_of_scope_node ──► END
                    └─► agent_node ──┬─► END (final answer)
                                     └─► tools_node ──► agent_node (loop)
                                                    └─► max_iter_fallback ──► END

The router runs once per user turn (it sees only the latest human message).
The agent loop binds the six dataset tools and uses tool-calling. Every entry
into `agent_node` increments an iteration counter, and once it crosses
`MAX_ITERATIONS` the loop is redirected to a graceful fallback message.

Persistence is handled by a SqliteSaver checkpointer: each conversation is
keyed by a `thread_id` (set by the CLI from `--session`).
"""

from __future__ import annotations

import sqlite3
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import Settings
from .router import Route, build_router
from .tools import TOOLS

OUT_OF_SCOPE_REPLY = (
    "I can only answer questions about the Bitext customer-support dataset "
    "(categories, intents, example records, distributions, summaries of "
    "agent responses, etc.). That question is outside my scope, so I won't "
    "answer it. Try asking me something about the dataset instead."
)

MAX_ITER_REPLY = (
    "I wasn't able to reach a confident answer within my reasoning budget. "
    "Here is what I learned along the way — feel free to rephrase or ask a "
    "more specific follow-up."
)

AGENT_SYSTEM_PROMPT = """You are a data-analyst agent for the Bitext customer-support dataset.

The dataset has the columns: instruction, response, category, intent, flags.
Categories are upper-case (e.g. REFUND, SHIPPING, ACCOUNT); intents are
snake_case (e.g. get_refund, track_order).

You have six tools for exploring the dataset. Always prefer tool calls over
guessing. Typical patterns:

  * To answer "what categories exist?" → call `list_categories`.
  * To answer "how many X requests?" → if you are not 100% sure of the
    exact category/intent name, first call `list_intents` (optionally with a
    category) to discover the right label, then call `count_records`.
  * To answer "show me N examples of Y" → optionally `list_intents` first to
    confirm the label, then `get_examples`.
  * To answer "distribution of intents in CATEGORY" → call
    `intent_distribution`.
  * When the user describes a need in natural language without naming an
    intent (e.g. "people wanting their money back"), use `search_records`
    or `list_intents` to find the matching intent, then `get_examples`.

When summarizing categories or intent responses, fetch a representative
sample with `get_examples` (n between 10 and 30) and synthesize patterns
from the rows. Cite concrete examples in your summary.

For follow-up questions that reference earlier turns (e.g. "show me 3 more",
"what about refunds?", "total of the last two?"), use the conversation
history to resolve the reference — re-run only the tool calls you actually
need, and do simple arithmetic yourself.

# Recommendation mode

If the user asks what they should query next (e.g. "What should I query
next?", "Recommend something", "Suggest a follow-up", "What else could I
look at?"), you enter RECOMMENDATION MODE:

  1. Do NOT call any tools. Look at the conversation history and identify
     topics, categories, or intents the user has already explored.
  2. Propose exactly ONE specific, concrete follow-up query in natural
     language, anchored in something the user has shown interest in. Name
     the tool you would call and the arguments you would pass. Example:
     "Based on your interest in refunds, you might want to see the
      distribution of intents in the REFUND category — I'd call
      `intent_distribution(category='REFUND')`. Should I run it?"
  3. End your reply with an explicit confirmation question
     (e.g. "Should I run it?" / "Want me to go ahead?").
  4. Wait for the user's next message before doing anything.

If the user refines the suggestion ("I'd rather see examples", "make it
SHIPPING instead", "5 not 3"), revise the proposed query and ask for
confirmation again — still do not call any tools.

If the user confirms ("yes", "go ahead", "do it", "sure", "please"),
execute the most recently proposed tool call(s) and present the results.

If the user says "no" or proposes a different direction, propose a new
query instead — do not execute the previous one.

Keep final answers concise. If a tool returns no matches, say so plainly.
"""


class AgentState(TypedDict):
    """Graph state. `add_messages` merges new messages into the list."""

    messages: Annotated[list[BaseMessage], add_messages]
    route: Optional[Route]
    iterations: int


def _build_agent_llm(settings: Settings):
    return ChatOpenAI(
        model=settings.agent_model,
        api_key=settings.nebius_api_key.get_secret_value(),
        base_url=settings.nebius_base_url,
        temperature=0,
    ).bind_tools(TOOLS)


def build_graph(settings: Settings, checkpointer):
    """Compile and return the LangGraph state machine."""
    classify = build_router(settings)
    llm = _build_agent_llm(settings)
    tool_node = ToolNode(TOOLS)

    # ------------------------------------------------------------------ #
    # Nodes                                                              #
    # ------------------------------------------------------------------ #

    def router_node(state: AgentState) -> dict:
        """Classify the latest human message and store the route in state."""
        user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        if not user_msgs:
            return {"route": "out_of_scope"}
        latest = user_msgs[-1].content
        decision = classify(latest, history=state["messages"][:-1])
        return {"route": decision.route}

    def agent_node(state: AgentState) -> dict:
        """Run the tool-using LLM once. The conditional edge decides next hop."""
        # Insert system prompt if the conversation does not already start with one.
        msgs: list[BaseMessage] = state["messages"]
        if not msgs or not isinstance(msgs[0], SystemMessage):
            msgs = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *msgs]
        ai = llm.invoke(msgs)
        return {
            "messages": [ai],
            "iterations": state.get("iterations", 0) + 1,
        }

    def out_of_scope_node(state: AgentState) -> dict:
        return {"messages": [AIMessage(content=OUT_OF_SCOPE_REPLY)]}

    def max_iter_fallback_node(state: AgentState) -> dict:
        # Collect the last few tool observations as a short tail.
        recent_obs: list[str] = []
        for m in reversed(state["messages"]):
            if m.type == "tool":
                recent_obs.append(f"- {m.name}: {str(m.content)[:200]}")
                if len(recent_obs) >= 3:
                    break
        recent_obs.reverse()
        body = MAX_ITER_REPLY
        if recent_obs:
            body += "\n\nRecent observations:\n" + "\n".join(recent_obs)
        return {"messages": [AIMessage(content=body)]}

    # ------------------------------------------------------------------ #
    # Edges                                                              #
    # ------------------------------------------------------------------ #

    def route_after_router(state: AgentState) -> Literal["agent", "out_of_scope"]:
        return "out_of_scope" if state.get("route") == "out_of_scope" else "agent"

    def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    def route_after_tools(
        state: AgentState,
    ) -> Literal["agent", "max_iter_fallback"]:
        if state.get("iterations", 0) >= settings.max_iterations:
            return "max_iter_fallback"
        return "agent"

    # ------------------------------------------------------------------ #
    # Graph                                                              #
    # ------------------------------------------------------------------ #

    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("max_iter_fallback", max_iter_fallback_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"agent": "agent", "out_of_scope": "out_of_scope"},
    )
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", END: END},
    )
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "max_iter_fallback": "max_iter_fallback"},
    )
    graph.add_edge("out_of_scope", END)
    graph.add_edge("max_iter_fallback", END)

    return graph.compile(checkpointer=checkpointer)


def open_checkpointer(settings: Settings):
    """Open a SqliteSaver bound to the configured db path.

    Returns a context-manager-style object the caller must close. We open the
    connection with `check_same_thread=False` because LangGraph may invoke
    checkpoint operations from worker threads.
    """
    settings.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False)
    return SqliteSaver(conn)
