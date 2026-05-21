# Data Analyst Agent — Bitext Customer Support

A LangGraph ReAct agent that answers questions about the
[Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
dataset. Tools are also re-exposed via a **FastMCP** server.

Handles three classes of question:

| Type | Example |
|---|---|
| **Structured** | *"How many refund requests did we get?"* → `list_intents` → `count_records` |
| **Unstructured** | *"Summarize how agents respond to complaint intents."* |
| **Out-of-scope** | *"Who is the president of France?"* → polite decline |

Conversation memory is persisted to SQLite. The same `--session` id resumes the same thread after a restart.

---

## Quick start

```bash
make install          # uv sync
make env              # cp .env.example .env  — then paste your NEBIUS_API_KEY
make run              # CLI, session = "default"
```

`make help` lists every target. The most useful ones:

| Command | What it does |
|---|---|
| `make run` | CLI (use `make run SESSION=foo USER=uri` to set session + user) |
| `make ui` | Streamlit chat UI |
| `make mcp` | FastMCP server over stdio (Claude Desktop / inspector) |
| `make mcp-http` | FastMCP server over HTTP on `:8000` |
| `make reset` | Wipe dataset cache + conversation memory db |

First CLI/UI run downloads the Bitext dataset from HuggingFace and caches it as `.cache/bitext_customer_support.parquet`. Subsequent runs are instant.

---

## MCP server (Task 3)

Six tools are exposed:
`list_categories`, `list_intents`, `count_records`, `get_examples`, `intent_distribution`, `search_records`.

Start over HTTP, then call from any Python client:

```bash
make mcp-http
```

```python
import asyncio
from fastmcp import Client

async def main():
    async with Client("http://127.0.0.1:8000/mcp/") as client:
        print([t.name for t in await client.list_tools()])
        n = await client.call_tool("count_records", {"intent": "get_refund"})
        print("refund requests:", n.data)

asyncio.run(main())
```

For Claude Desktop, point `claude_desktop_config.json` at `make mcp`:

```json
{
  "mcpServers": {
    "bitext": {
      "command": "make",
      "args": ["mcp"],
      "cwd": "/absolute/path/to/data_analyst_agent_hw_3"
    }
  }
}
```

---

## User profile (Task 2b)

Each user has a small persistent profile **separate** from the
conversation history. The profile is per-`--user`; conversations are
per-`--session`. One user can have many sessions, all sharing one profile.

**What's stored** (`./profiles/<user_id>.json`): name, role, recurring
interests, preferences, other lasting facts.

**How it updates** — a dedicated `profile_extractor` node runs on every
non-out-of-scope turn. It uses the small router model with structured
output (`ProfileDelta`) to scan the user's latest message for lasting
facts and merge them into the profile. Trivia and one-off queries are
ignored. This is more reliable than asking the main agent to remember
profiles via a tool.

**How it's read** — every agent turn rebuilds the system prompt with the
current profile facts. Asking *"What do you remember about me?"* is
answered directly from the prompt, no tool call.

```
make run USER=uri SESSION=t1
You> I'm Uri and I work on the refund team. I prefer concise answers.
[profile_extractor writes name, role, preference]
[agent] Got it, Uri — happy to help

# even after restart, in a brand-new session
make run USER=uri SESSION=somewhere-else
You> What do you remember about me?
[agent] Your name is Uri, you work as a data analyst on the refund team,
        you have a recurring interest in refunds, and you prefer concise
        answers.
```

Different `--user` ids get completely isolated profiles.

---

## Query recommendations (Bonus B)

Ask *"what should I query next?"* (or any phrasing like "recommend something",
"suggest a follow-up") and the agent will:

1. Look at your conversation so far.
2. Propose **one** concrete follow-up query — naming the exact tool + args
   it would call — and ask for confirmation.
3. Refine the proposal if you push back (*"make it 5 not 3"*, *"I'd rather see
   examples"*).
4. **Only execute** once you confirm (*"yes"*, *"go ahead"*).

Example session:

```
You> How many refund requests did we get?
[agent runs list_intents → count_records → answers]

You> What should I query next?
[agent] Based on your interest in refund data, you might want to see the
        distribution of intents in the REFUND category — I'd call
        intent_distribution(category='REFUND'). Should I run it?

You> I'd rather see 5 examples
[agent] Then I'd run get_examples(category='REFUND', n=5). Go ahead?

You> yes
[agent runs the tool and shows results]
```

---

## Streamlit UI (Bonus A)

```bash
make ui
```

Sidebar has a `Session ID` input (switch / resume) and `➕ New conversation` button. Each turn shows the router decision, every tool call (🔧 with args), every tool result (📊 in an expander), and the final answer. Streamlit and CLI share the same SQLite checkpointer — the same session id continues the same thread in either UI.

---

## Architecture

```
START → router ─┬─► out_of_scope ──► END
                └─► profile_extractor ──► agent ─┬─► END
                                                 └─► tools ─┬─► agent (loop)
                                                            └─► max_iter_fallback ──► END
```

| File | Role |
|---|---|
| `src/data_analyst_agent/config.py` | `pydantic-settings` config loaded from `.env` |
| `src/data_analyst_agent/data.py` | HuggingFace dataset loader + parquet cache |
| `src/data_analyst_agent/tools.py` | Six tools, each with a Pydantic input schema and typed return |
| `src/data_analyst_agent/router.py` | `structured` / `unstructured` / `out_of_scope` classifier (`with_structured_output`) |
| `src/data_analyst_agent/agent.py` | LangGraph `StateGraph` + profile-extractor node + max-iter fallback |
| `src/data_analyst_agent/memory.py` | SqliteSaver checkpointer + session listing + user-profile store |
| `src/data_analyst_agent/errors.py` | Friendly translation for backend errors |
| `src/data_analyst_agent/cli.py` | Rich REPL with reasoning trace |
| `src/data_analyst_agent/mcp_server.py` | FastMCP server re-exposing the tools |
| `streamlit_app.py` | Streamlit chat UI (Bonus A) |

**Router**: a dedicated node that runs before the ReAct loop. Out-of-scope queries short-circuit to a fixed polite decline so the LLM never answers from general knowledge.

**Max iterations**: `MAX_ITERATIONS` (default `12`) is checked after each `tools → agent` hop. If exceeded, the graph routes to a fallback message containing the most recent tool observations.

**Persistent memory**: `--session <id>` becomes the LangGraph `thread_id`; `SqliteSaver` rehydrates the full message history from `./agent_memory.db` so follow-ups like *"3 more"* or *"total of the last two?"* work across restarts.

---

## Models (Nebius Token Factory)

Two models through the same OpenAI-compatible endpoint:

| Role | Model | Why |
|---|---|---|
| Router | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 30B MoE with 3B active params — cheap and fast, strong at structured output for the enum decision. |
| Agent | `meta-llama/Llama-3.3-70B-Instruct` | Dense 70B — strong tool-calling and summarization for the ReAct loop. |

Override either via `.env` (`ROUTER_MODEL`, `AGENT_MODEL`).

---

## CLI commands

| Command | Action |
|---|---|
| `/help` | Show help |
| `/session` | Print current session and user ids |
| `/new <id>` | Switch to a different session id |
| `/user [<id>]` | Print or switch the user id (profile is per-user) |
| `/exit` (or Ctrl-D) | Quit |
