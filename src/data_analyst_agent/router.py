"""Query router.

Classifies an incoming user query into one of:
  * `structured`    — concrete, data-driven (counts, lists, filters).
  * `unstructured`  — open-ended, requires reading and summarizing rows.
  * `out_of_scope`  — unrelated to the dataset; the agent will decline.

This is a dedicated graph node that runs before the agent loop. The decision
controls whether we enter the ReAct loop at all (out-of-scope short-circuits
to a polite decline so we never answer from the LLM's general knowledge).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .config import Settings

Route = Literal["structured", "unstructured", "out_of_scope"]


class RouteDecision(BaseModel):
    """Structured output schema enforced on the router LLM."""

    route: Route = Field(
        description=(
            "One of 'structured', 'unstructured', or 'out_of_scope'. "
            "Pick exactly one based on the user's most recent message."
        )
    )
    reason: str = Field(
        description="Short justification (one sentence)."
    )


_SYSTEM_PROMPT = """You classify user queries about a customer-support dataset.

The dataset (Bitext Customer Support) is a tagged collection of customer
utterances paired with agent responses, labeled by category (e.g. REFUND,
SHIPPING, ACCOUNT, ORDER, FEEDBACK) and intent (e.g. get_refund, track_order).

Classify the user's most recent message into exactly one route:

- "structured": answerable with a concrete count, list, filter, or distribution
  over the dataset. Examples:
    * "What categories exist in the dataset?"
    * "How many refund requests did we get?"
    * "Show me 3 examples from the SHIPPING intent."
    * "What's the distribution of intents in ACCOUNT?"

- "unstructured": about the dataset, but answering it requires reading rows
  and summarizing in natural language. Examples:
    * "Summarize the FEEDBACK category."
    * "How do agents typically respond to cancellation requests?"

- "out_of_scope": not about this dataset. General-knowledge questions,
  unrelated tasks, creative writing, advice, etc. Examples:
    * "Who is the president of France?"
    * "Write me a poem about customer service."
    * "What's the best CRM software?"

Follow-up messages that clearly reference earlier dataset queries
("Show me 3 more", "What about refunds?", "Total of the last two?") are
structured or unstructured, not out_of_scope.

Recommendation requests about the dataset ("What should I query next?",
"Recommend something", "Suggest a follow-up") are structured, even though
the agent answers them in natural language.

Confirmations or refinements of an agent's prior suggestion ("yes", "go
ahead", "do it", "no", "I'd rather see X", "make it 5 not 3") are
structured — they continue an in-progress dataset conversation.

Questions or statements about the user themselves ("what do you remember
about me?", "I'm Uri", "my name is Alice", "I prefer concise answers")
are structured — the agent maintains a user profile and these update or
read it.

Respond with the JSON schema you've been given.
"""


def build_router(settings: Settings):
    """Return a callable that classifies a list of messages into a Route."""
    llm = ChatOpenAI(
        model=settings.router_model,
        api_key=settings.nebius_api_key.get_secret_value(),
        base_url=settings.nebius_base_url,
        temperature=0,
    ).with_structured_output(RouteDecision)

    def classify(user_query: str, history: list | None = None) -> RouteDecision:
        """Run the router on a single user query, with optional prior context."""
        messages: list = [SystemMessage(content=_SYSTEM_PROMPT)]
        # Keep router context shallow — only the last couple of turns matter
        # for resolving follow-up references like "3 more".
        if history:
            for m in history[-4:]:
                if isinstance(m, (HumanMessage, AIMessage)):
                    messages.append(m)
        messages.append(HumanMessage(content=user_query))
        return llm.invoke(messages)

    return classify
