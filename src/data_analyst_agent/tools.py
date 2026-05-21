"""Tools the agent can invoke to analyze the Bitext dataset.

Each tool has:
  * a Pydantic `BaseModel` input schema with field descriptions,
  * a typed return value (Pydantic model or primitive),
  * a docstring that doubles as the LLM-facing tool description.

The same tool functions are bound to the LangGraph agent (in `agent.py`) and
re-exposed as MCP tools (in `mcp_server.py`).
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .data import get_dataframe


# ---------------------------------------------------------------------------
# Return-value models
# ---------------------------------------------------------------------------


class CategoryStat(BaseModel):
    """One row per top-level category."""

    name: str = Field(description="Category name, e.g. 'REFUND'.")
    count: int = Field(description="Number of records in this category.")


class IntentStat(BaseModel):
    """One row per intent, with its parent category."""

    name: str = Field(description="Intent name, e.g. 'get_refund'.")
    category: str = Field(description="Parent category of the intent.")
    count: int = Field(description="Number of records with this intent.")


class Example(BaseModel):
    """A single dataset row, trimmed to the fields the agent cares about."""

    instruction: str = Field(description="The customer's utterance.")
    response: str = Field(description="The agent's response.")
    category: str = Field(description="Top-level category label.")
    intent: str = Field(description="Fine-grained intent label.")


# ---------------------------------------------------------------------------
# Tool input schemas
# ---------------------------------------------------------------------------


class _NoArgs(BaseModel):
    """Empty input schema for tools that take no arguments."""


class ListIntentsInput(BaseModel):
    category: Optional[str] = Field(
        default=None,
        description=(
            "Optional category name to filter intents to. "
            "If omitted, returns intents across all categories. "
            "Case-insensitive."
        ),
    )


class CountRecordsInput(BaseModel):
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter (case-insensitive).",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Optional intent filter (case-insensitive).",
    )


class GetExamplesInput(BaseModel):
    category: Optional[str] = Field(
        default=None, description="Optional category filter (case-insensitive)."
    )
    intent: Optional[str] = Field(
        default=None, description="Optional intent filter (case-insensitive)."
    )
    n: int = Field(
        default=5,
        ge=1,
        le=50,
        description="How many examples to return. Capped at 50.",
    )


class IntentDistributionInput(BaseModel):
    category: str = Field(
        description="The category whose intent distribution we want (case-insensitive).",
    )


class SearchRecordsInput(BaseModel):
    query: str = Field(
        description=(
            "Free-text search string. Matches against the customer instruction. "
            "Use this when the user describes a need in natural language but "
            "does not name an exact intent or category (e.g. 'money back', "
            "'lost package')."
        ),
    )
    n: int = Field(
        default=5,
        ge=1,
        le=50,
        description="How many matching examples to return. Capped at 50.",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _filtered_frame(category: Optional[str], intent: Optional[str]):
    """Apply optional category and intent filters with case-insensitive match."""
    df = get_dataframe()
    if category is not None:
        df = df[df["category"].str.casefold() == category.casefold()]
    if intent is not None:
        df = df[df["intent"].str.casefold() == intent.casefold()]
    return df


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def list_categories() -> list[CategoryStat]:
    """Return every top-level category in the dataset with its row count.

    Use this when the user asks what categories exist, or you need to discover
    valid category names before filtering with another tool.
    """
    df = get_dataframe()
    counts = df["category"].value_counts().sort_values(ascending=False)
    return [CategoryStat(name=str(name), count=int(c)) for name, c in counts.items()]


def list_intents(category: Optional[str] = None) -> list[IntentStat]:
    """Return intents in the dataset, optionally narrowed to one category.

    Each row pairs an intent with its parent category and a row count.
    Use this to discover the exact intent name (e.g. 'get_refund') before
    filtering with `count_records` or `get_examples`.
    """
    df = _filtered_frame(category=category, intent=None)
    grouped = (
        df.groupby(["intent", "category"]).size().reset_index(name="count")
    )
    grouped = grouped.sort_values("count", ascending=False)
    return [
        IntentStat(name=str(r.intent), category=str(r.category), count=int(r.count))
        for r in grouped.itertuples(index=False)
    ]


def count_records(
    category: Optional[str] = None, intent: Optional[str] = None
) -> int:
    """Count records matching an optional category and/or intent filter.

    Returns 0 if no records match. Pass neither argument to get the total
    dataset size. Combine with `list_intents` / `list_categories` first if
    you're not yet sure of the exact filter name.
    """
    return int(len(_filtered_frame(category=category, intent=intent)))


def get_examples(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    n: int = 5,
) -> list[Example]:
    """Return up to `n` example records matching an optional filter.

    Each example includes the customer instruction, the agent's response, and
    the category/intent labels. Use this to show the user concrete rows or to
    feed examples into a downstream summarization step.
    """
    df = _filtered_frame(category=category, intent=intent)
    if len(df) == 0:
        return []
    sample = df.sample(n=min(n, len(df)), random_state=None)
    return [
        Example(
            instruction=str(r.instruction),
            response=str(r.response),
            category=str(r.category),
            intent=str(r.intent),
        )
        for r in sample.itertuples(index=False)
    ]


def intent_distribution(category: str) -> dict[str, int]:
    """Return a mapping of intent → row count for a single category.

    Use this when the user asks for the distribution of intents within a
    specific category. Returns an empty dict if the category does not exist.
    """
    df = _filtered_frame(category=category, intent=None)
    counts = df["intent"].value_counts()
    return {str(name): int(c) for name, c in counts.items()}


def search_records(query: str, n: int = 5) -> list[Example]:
    """Keyword-search customer instructions and return matching examples.

    Case-insensitive substring match against the `instruction` column.
    Use this when the user describes a customer need in their own words
    (e.g. 'money back', 'lost package') and you need to find which intent
    or category covers it.
    """
    df = get_dataframe()
    mask = df["instruction"].str.contains(query, case=False, na=False, regex=False)
    hits = df[mask]
    if len(hits) == 0:
        return []
    sample = hits.sample(n=min(n, len(hits)), random_state=None)
    return [
        Example(
            instruction=str(r.instruction),
            response=str(r.response),
            category=str(r.category),
            intent=str(r.intent),
        )
        for r in sample.itertuples(index=False)
    ]


def update_user_profile(
    name: Optional[str] = None,
    role: Optional[str] = None,
    add_interest: Optional[str] = None,
    add_preference: Optional[str] = None,
    add_fact: Optional[str] = None,
    config: Annotated[Optional[RunnableConfig], InjectedToolArg] = None,
) -> str:
    """Save lasting facts about the user to their persistent profile.

    Use this whenever the user shares something that should be remembered
    across sessions: their name, role, recurring interests, or preferences
    for how you answer. Fields you don't pass are left unchanged; the
    `add_*` fields append to a list (deduplicated). Do NOT store trivia,
    one-off questions, or ephemeral conversation context.
    """
    from .config import load_settings
    from .memory import load_profile, save_profile

    import sys
    print(f"[DEBUG tool] config received: {config!r}", file=sys.stderr)

    user_id = "default"
    if config is not None:
        user_id = (config.get("configurable") or {}).get("user_id", "default")
    print(f"[DEBUG tool] resolved user_id={user_id!r}", file=sys.stderr)

    settings = load_settings()
    profile = load_profile(settings.profile_dir, user_id)

    if name:
        profile.name = name
    if role:
        profile.role = role
    if add_interest and add_interest not in profile.interests:
        profile.interests.append(add_interest)
    if add_preference and add_preference not in profile.preferences:
        profile.preferences.append(add_preference)
    if add_fact and add_fact not in profile.other_facts:
        profile.other_facts.append(add_fact)

    save_profile(settings.profile_dir, profile)
    return f"Profile updated. Current profile: {profile.model_dump_json()}"


# ---------------------------------------------------------------------------
# LangChain tool wrappers (bound to the agent)
# ---------------------------------------------------------------------------


def _wrap(func, name: str, args_schema: type[BaseModel]) -> StructuredTool:
    """Create a LangChain StructuredTool with the function's docstring as the description."""
    return StructuredTool.from_function(
        func=func,
        name=name,
        description=func.__doc__ or "",
        args_schema=args_schema,
    )


TOOLS: list[StructuredTool] = [
    _wrap(list_categories, "list_categories", _NoArgs),
    _wrap(list_intents, "list_intents", ListIntentsInput),
    _wrap(count_records, "count_records", CountRecordsInput),
    _wrap(get_examples, "get_examples", GetExamplesInput),
    _wrap(intent_distribution, "intent_distribution", IntentDistributionInput),
    _wrap(search_records, "search_records", SearchRecordsInput),
]


# Convenience map for MCP server registration
RAW_TOOLS = {
    "list_categories": (list_categories, _NoArgs),
    "list_intents": (list_intents, ListIntentsInput),
    "count_records": (count_records, CountRecordsInput),
    "get_examples": (get_examples, GetExamplesInput),
    "intent_distribution": (intent_distribution, IntentDistributionInput),
    "search_records": (search_records, SearchRecordsInput),
}
