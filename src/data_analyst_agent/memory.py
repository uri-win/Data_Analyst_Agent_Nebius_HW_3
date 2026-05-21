"""Persistence layer for conversation memory.

Owns the SQLite-backed LangGraph checkpointer and any read-only queries over
the checkpoint database (e.g. listing existing sessions for the UI). The
graph itself only depends on the abstract checkpointer interface — this
module keeps the storage details out of `agent.py`.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from .config import Settings


def open_checkpointer(settings: Settings) -> SqliteSaver:
    """Open a SqliteSaver bound to the configured DB path.

    Opens the connection with `check_same_thread=False` because LangGraph
    may invoke checkpoint operations from worker threads (e.g. when the
    Streamlit app streams updates).
    """
    settings.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.checkpoint_db_path, check_same_thread=False)
    return SqliteSaver(conn)


def list_session_ids(db_path: str | Path) -> list[str]:
    """Return every thread_id present in the checkpoint database, most-recent first.

    Returns an empty list if the DB doesn't exist yet (no conversations stored).
    Recency is approximated by the last `rowid` per thread, which reflects
    insertion order in SQLite when no explicit rowid alias is used.
    """
    path = Path(db_path)
    if not path.exists():
        return []
    conn = sqlite3.connect(path)
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        )
        if cur.fetchone() is None:
            return []
        cur = conn.execute(
            "SELECT thread_id FROM ("
            "  SELECT thread_id, MAX(rowid) AS r FROM checkpoints GROUP BY thread_id"
            ") ORDER BY r DESC"
        )
        return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()
