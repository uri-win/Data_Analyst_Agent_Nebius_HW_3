"""Interactive command-line interface for the data-analyst agent.

Run with::

    python main.py                       # uses session "default"
    python main.py --session my_thread   # resumes (or creates) that session

Each user turn streams the agent's reasoning steps — router decision, tool
calls and their observations — followed by the final answer. The session id
becomes the LangGraph `thread_id`, so re-running with the same `--session`
flag restores the same conversation from the SQLite checkpointer.
"""

from __future__ import annotations

import argparse
import json
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from .agent import build_graph
from .config import load_settings
from .data import dataset_stats
from .errors import humanize_error
from .memory import open_checkpointer

console = Console()

HELP = """\
Commands:
  /exit         quit (Ctrl-D also works)
  /new <id>     switch to a fresh session id
  /session      print the current session and user ids
  /user [<id>]  print or switch the user id (profile is per-user)
  /help         show this message
"""


def _format_tool_args(args: dict | None) -> str:
    if not args:
        return "()"
    try:
        return "(" + ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in args.items()) + ")"
    except TypeError:
        return f"({args!r})"


def _format_tool_result(content) -> str:
    text = str(content)
    if len(text) > 600:
        return text[:600] + " …(truncated)"
    return text


def _render_message(msg) -> None:
    """Print a single message (AI tool call / AI content / tool observation)."""
    if isinstance(msg, AIMessage):
        if msg.tool_calls:
            for call in msg.tool_calls:
                console.print(
                    Text.assemble(
                        ("[agent] ", "bold cyan"),
                        ("tool_call: ", "dim"),
                        (call["name"], "bold yellow"),
                        (_format_tool_args(call.get("args")), "yellow"),
                    )
                )
        elif msg.content:
            console.print(
                Panel(
                    str(msg.content),
                    title="agent",
                    border_style="green",
                    padding=(0, 1),
                )
            )
    elif isinstance(msg, ToolMessage):
        console.print(
            Text.assemble(
                ("[obs]   ", "bold magenta"),
                (f"{msg.name}: ", "dim"),
                (_format_tool_result(msg.content), "white"),
            )
        )


def run_one_turn(graph, user_input: str, thread_id: str, user_id: str) -> None:
    """Stream a single user turn through the graph, printing reasoning."""
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

    # Count messages already persisted for this thread so we don't re-render
    # the full conversation history at the start of every turn — stream_mode
    # "values" yields the *full* state each step, including prior turns.
    try:
        snap = graph.get_state(config)
        rendered = len(snap.values.get("messages", [])) if snap and snap.values else 0
    except Exception:  # noqa: BLE001
        rendered = 0

    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "iterations": 0,
        "route": None,
    }

    route_printed = False

    for chunk in graph.stream(initial_state, config=config, stream_mode="values"):
        if not route_printed and chunk.get("route"):
            console.print(
                Text.assemble(
                    ("[router] ", "bold blue"),
                    (chunk["route"], "bold white"),
                )
            )
            route_printed = True

        msgs = chunk.get("messages", [])
        for m in msgs[rendered:]:
            # Skip the human echo — the user just typed it, no need to reprint.
            if isinstance(m, HumanMessage):
                continue
            _render_message(m)
        rendered = len(msgs)


def _banner(session_id: str, user_id: str) -> None:
    try:
        stats = dataset_stats()
        sub = f"{stats['rows']:,} rows · {stats['categories']} categories · {stats['intents']} intents"
    except Exception as exc:  # noqa: BLE001
        sub = f"(dataset not yet loaded: {exc})"
    console.print(
        Panel.fit(
            f"[bold]Bitext Data Analyst[/bold]\n"
            f"user:    [cyan]{user_id}[/cyan]\n"
            f"session: [cyan]{session_id}[/cyan]\n"
            f"{sub}\n"
            f"type [bold]/help[/bold] for commands",
            border_style="blue",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="data-analyst-agent",
        description="Interactive REPL for the Bitext data-analyst agent.",
    )
    parser.add_argument(
        "--session",
        default="default",
        help="Session id (== LangGraph thread_id). Restores prior conversation if it exists.",
    )
    parser.add_argument(
        "--user",
        default="default",
        help=(
            "User id for the persistent profile. Distilled facts (name, role, "
            "interests, preferences) persist across all sessions for this user."
        ),
    )
    args = parser.parse_args(argv)
    session_id = args.session
    user_id = args.user

    settings = load_settings()
    checkpointer = open_checkpointer(settings)
    graph = build_graph(settings, checkpointer)

    _banner(session_id, user_id)

    while True:
        try:
            user_input = console.input("[bold]You>[/bold] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd, *rest = user_input[1:].split(maxsplit=1)
            cmd = cmd.lower()
            if cmd == "exit":
                break
            if cmd == "help":
                console.print(HELP)
                continue
            if cmd == "session":
                console.print(
                    f"session: [cyan]{session_id}[/cyan]   user: [cyan]{user_id}[/cyan]"
                )
                continue
            if cmd == "user":
                if not rest:
                    console.print(f"user: [cyan]{user_id}[/cyan]")
                else:
                    user_id = rest[0].strip()
                    console.print(Rule(f"switched to user [cyan]{user_id}[/cyan]"))
                continue
            if cmd == "new":
                if not rest:
                    console.print("[red]usage: /new <session_id>[/red]")
                    continue
                session_id = rest[0].strip()
                console.print(Rule(f"switched to session [cyan]{session_id}[/cyan]"))
                continue
            console.print(f"[red]unknown command: /{cmd}[/red]")
            continue

        try:
            run_one_turn(graph, user_input, session_id, user_id)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]{humanize_error(exc)}[/red]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
