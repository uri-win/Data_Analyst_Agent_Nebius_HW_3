"""Persistence layer for conversation memory.

Two storage concerns live here:

  1. *Episodic* — the LangGraph SQLite checkpointer that records every
     conversation turn (per `thread_id` == session id).
  2. *Semantic* — a per-user JSON profile of distilled, lasting facts
     (name, role, recurring interests, preferences). Stored at
     `<profile_dir>/<user_id>.json`, separate from conversation history.

The graph itself only depends on the abstract checkpointer interface and
the small read/write helpers below — this module keeps storage details out
of `agent.py`.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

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


# --------------------------------------------------------------------------- #
# User profile (Task 2b)                                                      #
# --------------------------------------------------------------------------- #


class UserProfile(BaseModel):
    """Distilled, persistent facts about a single user.

    Lives on disk as one JSON file per `user_id`. Updated by the agent when
    it learns lasting facts in conversation (name, role, recurring topics,
    preferences). NOT a replay of past messages.
    """

    user_id: str
    name: Optional[str] = None
    role: Optional[str] = None
    interests: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    other_facts: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return (
            self.name is None
            and self.role is None
            and not self.interests
            and not self.preferences
            and not self.other_facts
        )


def _profile_path(profile_dir: Path, user_id: str) -> Path:
    """Sanitize the user_id into a safe filename under profile_dir."""
    safe = "".join(c for c in user_id if c.isalnum() or c in "-_") or "default"
    return Path(profile_dir) / f"{safe}.json"


def load_profile(profile_dir: str | Path, user_id: str) -> UserProfile:
    """Load a profile from disk, or return an empty one if none exists."""
    path = _profile_path(Path(profile_dir), user_id)
    if path.exists():
        try:
            return UserProfile.model_validate_json(path.read_text())
        except Exception:  # noqa: BLE001 — fall through to a fresh profile
            pass
    return UserProfile(user_id=user_id)


def save_profile(profile_dir: str | Path, profile: UserProfile) -> None:
    """Atomically save a profile to disk."""
    pdir = Path(profile_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    path = _profile_path(pdir, profile.user_id)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(profile.model_dump_json(indent=2))
    tmp.replace(path)


class ProfileDelta(BaseModel):
    """Facts extracted from a single user message, to merge into the profile.

    Every field is optional. The `found_anything` flag lets the extractor say
    "this message had no profile-relevant content" without needing to coerce
    empty strings.
    """

    found_anything: bool = Field(
        description="True if the message contained any lasting personal fact about the user."
    )
    name: Optional[str] = Field(
        default=None,
        description="The user's name, only if explicitly stated (e.g. \"I'm Uri\", \"my name is Alice\").",
    )
    role: Optional[str] = Field(
        default=None,
        description="The user's role or job, only if explicitly stated.",
    )
    add_interest: Optional[str] = Field(
        default=None,
        description="A topic/category the user shows recurring interest in.",
    )
    add_preference: Optional[str] = Field(
        default=None,
        description="A preference about how the agent answers (e.g. 'prefers concise').",
    )
    add_fact: Optional[str] = Field(
        default=None,
        description="Any other lasting fact about the user that doesn't fit elsewhere.",
    )


def merge_delta(profile: UserProfile, delta: ProfileDelta) -> UserProfile:
    """Apply a ProfileDelta to a UserProfile in-place; return the same profile."""
    if delta.name:
        profile.name = delta.name
    if delta.role:
        profile.role = delta.role
    if delta.add_interest and delta.add_interest not in profile.interests:
        profile.interests.append(delta.add_interest)
    if delta.add_preference and delta.add_preference not in profile.preferences:
        profile.preferences.append(delta.add_preference)
    if delta.add_fact and delta.add_fact not in profile.other_facts:
        profile.other_facts.append(delta.add_fact)
    return profile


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
