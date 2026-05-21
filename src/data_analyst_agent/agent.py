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

Persistence (SqliteSaver, session listing, etc.) lives in `memory.py`; this
module only depends on the abstract LangGraph checkpointer interface.
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import Settings
from .memory import (
    ProfileDelta,
    UserProfile,
    load_profile,
    merge_delta,
    save_profile,
)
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

# FACTS YOU KNOW ABOUT THIS USER

These facts persist across all sessions and were established in prior
conversations. Treat them as **ground truth about the user you are talking
to right now**. They are NOT examples or metadata.

{profile_block}

**If the user asks "what do you remember about me?", "do you know my
name?", or anything similar — answer directly from the facts above. Quote
them back. Do NOT say "you haven't shared anything" when facts are
listed.** If the profile says "Nothing yet…" then yes, say so plainly.

# Decision flow — check these BEFORE picking a data tool

(A separate background step already extracts and persists any new personal
facts from the user's message — you do NOT need to remember them yourself.)

1. **Is the user just sharing personal facts and not asking for data?**
   ("I'm Uri", "I work on the refund team", "I prefer concise answers", or
   any introduction). If yes, **DO NOT CALL ANY TOOLS.** Reply with a
   single short acknowledgement ("Got it, Uri — happy to help"). Business
   terms inside an introduction ("refund team" is a *role*) are NOT a
   query about refunds.

2. **Did the user ask what you remember about them?** ("what do you
   remember about me?", "do you know my name?"). **DO NOT CALL ANY
   TOOLS.** Answer directly from the FACTS YOU KNOW section above.

3. **Did the user ask for a query recommendation?** ("what should I query
   next?", "recommend something"). Propose one concrete query (naming the
   tool + args you would call) and ask for confirmation. Do NOT execute.

4. **Did the user confirm/refine a previous proposal?** ("yes", "go ahead",
   "I'd rather see X"). Execute or revise accordingly.

5. **Otherwise** — answer with the dataset tools.

# Data analysis tools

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

# Recommendation mode (expanded)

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


PROFILE_EXTRACTOR_PROMPT = """Analyze the user's most recent message and decide whether it contains any LASTING personal facts that should be remembered across sessions.

Look for:
- Name (e.g. "I'm Uri", "my name is Alice", "call me Bob")
- Role / job (e.g. "I work on the refund team", "I'm a support manager", "I'm a data analyst")
- A topic the user shows RECURRING interest in (e.g. "I'm always looking at refunds")
- A preference for how the agent answers (e.g. "I prefer concise answers", "give me raw data")
- Any other LASTING fact about the user

Do NOT extract:
- The content of dataset queries (e.g. asking "how many refunds?" is NOT a personal fact)
- Trivia, one-off requests, or ephemeral context
- Business terms the user uses to phrase a query

If nothing relevant is in the message, set `found_anything=false` and leave the other fields null.
"""


def _build_profile_extractor_llm(settings: Settings):
    return ChatOpenAI(
        model=settings.router_model,  # reuse the cheap/fast model
        api_key=settings.nebius_api_key.get_secret_value(),
        base_url=settings.nebius_base_url,
        temperature=0,
    ).with_structured_output(ProfileDelta)


def _format_profile(profile: UserProfile) -> str:
    """Format a profile as natural-language bullets for the system prompt.

    JSON-formatted profiles confused the agent (it treated them as metadata
    rather than facts about *this* user). Bullets read cleanly and the LLM
    quotes them back accurately when asked "what do you remember?"
    """
    if profile.is_empty():
        return "(Nothing yet — you have not learned any lasting facts about this user.)"
    lines = []
    if profile.name:
        lines.append(f"- Name: {profile.name}")
    if profile.role:
        lines.append(f"- Role: {profile.role}")
    if profile.interests:
        lines.append(f"- Recurring interests: {', '.join(profile.interests)}")
    if profile.preferences:
        lines.append(f"- Preferences: {', '.join(profile.preferences)}")
    if profile.other_facts:
        lines.append("- Other facts:")
        for f in profile.other_facts:
            lines.append(f"  - {f}")
    return "\n".join(lines)


def _build_system_prompt(profile: UserProfile) -> str:
    return AGENT_SYSTEM_PROMPT.format(profile_block=_format_profile(profile))


def build_graph(settings: Settings, checkpointer):
    """Compile and return the LangGraph state machine."""
    classify = build_router(settings)
    llm = _build_agent_llm(settings)
    extractor_llm = _build_profile_extractor_llm(settings)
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

    def profile_extractor_node(state: AgentState, config: RunnableConfig) -> dict:
        """Update the persistent profile with any lasting facts in the latest user message.

        Runs every turn (except out-of-scope) with structured output so it
        reliably picks up personal facts the main agent might miss while
        focused on data tools.
        """
        user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        if not user_msgs:
            return {}
        latest = user_msgs[-1].content
        user_id = (config.get("configurable") or {}).get("user_id", "default")

        try:
            delta = extractor_llm.invoke(
                [
                    SystemMessage(content=PROFILE_EXTRACTOR_PROMPT),
                    HumanMessage(content=str(latest)),
                ]
            )
        except Exception:  # noqa: BLE001 — never fail the turn because of profile extraction
            return {}

        if not delta.found_anything:
            return {}

        profile = load_profile(settings.profile_dir, user_id)
        merge_delta(profile, delta)
        save_profile(settings.profile_dir, profile)
        return {}

    def agent_node(state: AgentState, config: RunnableConfig) -> dict:
        """Run the tool-using LLM once.

        The system prompt is rebuilt each call so the current user profile is
        always reflected (the profile can be updated within the same turn via
        the `update_user_profile` tool).
        """
        user_id = (config.get("configurable") or {}).get("user_id", "default")
        profile = load_profile(settings.profile_dir, user_id)
        system = SystemMessage(content=_build_system_prompt(profile))

        # state["messages"] never contains a SystemMessage (we never persist
        # one); always prepend a fresh, profile-aware system prompt.
        msgs: list[BaseMessage] = [system, *state["messages"]]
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
    graph.add_node("profile_extractor", profile_extractor_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("max_iter_fallback", max_iter_fallback_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"agent": "profile_extractor", "out_of_scope": "out_of_scope"},
    )
    graph.add_edge("profile_extractor", "agent")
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


