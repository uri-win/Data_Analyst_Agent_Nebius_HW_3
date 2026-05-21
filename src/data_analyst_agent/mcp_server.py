"""FastMCP server that exposes the same dataset tools used by the agent.

Run with::

    python -m data_analyst_agent.mcp_server          # stdio transport (default)
    python -m data_analyst_agent.mcp_server --http   # streamable-http on :8000

External MCP clients (Claude Desktop, the `fastmcp dev` inspector, or any
other MCP client) can connect and call the same six tools the agent uses
internally — useful for ad-hoc data exploration without going through the
LangGraph loop.
"""

from __future__ import annotations

import argparse

from fastmcp import FastMCP

from .tools import (
    CategoryStat,
    Example,
    IntentStat,
)
from .tools import count_records as _count_records
from .tools import get_examples as _get_examples
from .tools import intent_distribution as _intent_distribution
from .tools import list_categories as _list_categories
from .tools import list_intents as _list_intents
from .tools import search_records as _search_records

mcp = FastMCP("bitext-data-analyst")


@mcp.tool
def list_categories() -> list[CategoryStat]:
    """Return every top-level category in the dataset with its row count."""
    return _list_categories()


@mcp.tool
def list_intents(category: str | None = None) -> list[IntentStat]:
    """List intents in the dataset, optionally filtered to one category."""
    return _list_intents(category=category)


@mcp.tool
def count_records(
    category: str | None = None, intent: str | None = None
) -> int:
    """Count records matching an optional category and/or intent filter."""
    return _count_records(category=category, intent=intent)


@mcp.tool
def get_examples(
    category: str | None = None,
    intent: str | None = None,
    n: int = 5,
) -> list[Example]:
    """Return up to `n` example records matching an optional filter."""
    return _get_examples(category=category, intent=intent, n=n)


@mcp.tool
def intent_distribution(category: str) -> dict[str, int]:
    """Return the count of each intent within a single category."""
    return _intent_distribution(category=category)


@mcp.tool
def search_records(query: str, n: int = 5) -> list[Example]:
    """Keyword-search customer instructions and return matching examples."""
    return _search_records(query=query, n=n)


def main() -> None:
    parser = argparse.ArgumentParser(description="FastMCP server for the Bitext dataset tools.")
    parser.add_argument(
        "--http",
        action="store_true",
        help="Serve over streamable HTTP on :8000 instead of stdio.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.http:
        mcp.run(transport="http", host=args.host, port=args.port)
    else:
        mcp.run()  # stdio


if __name__ == "__main__":
    main()
