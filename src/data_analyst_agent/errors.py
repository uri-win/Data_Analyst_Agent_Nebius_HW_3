"""User-facing error translation.

Both the CLI and the Streamlit UI wrap their per-turn work in `try/except`
and route exceptions through `humanize_error` so the user sees an actionable
message instead of a raw stack trace.
"""

from __future__ import annotations

from typing import Optional


def _status_code(exc: BaseException) -> Optional[int]:
    """Best-effort extraction of an HTTP-ish status code from an exception."""
    for attr in ("status_code", "code", "http_status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    # OpenAI-style: exc.response.status_code
    resp = getattr(exc, "response", None)
    sc = getattr(resp, "status_code", None) if resp is not None else None
    return sc if isinstance(sc, int) else None


def humanize_error(exc: BaseException) -> str:
    """Translate common backend errors into a short, actionable message."""
    msg = str(exc)
    low = msg.lower()
    status = _status_code(exc)

    if status == 401 or "authenticate" in low or "unauthorized" in low:
        return (
            "Authentication failed — your Nebius API key is missing or invalid.\n"
            "Fix: open `.env`, paste a fresh key from https://studio.nebius.com/, "
            "then click Reload config (or restart the app)."
        )
    if status == 404 and ("model" in low or "does not exist" in low):
        return (
            "Model not found. Check `AGENT_MODEL` / `ROUTER_MODEL` in `.env` — "
            "the name may be wrong or unavailable on your account."
        )
    if status == 429:
        return "Rate-limited by Nebius. Wait a moment and try again."
    if status is not None and status >= 500:
        return f"Nebius server error ({status}). Try again in a moment."
    if "connection" in low or "timed out" in low or "name or service" in low:
        return "Network error reaching Nebius. Check your connection."
    return f"Unexpected error: {msg}"
