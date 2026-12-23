"""Provider adapters for Conductor Core."""

from contextvars import ContextVar

# Limit retries inside an effort sweep without changing concurrent callers.
_single_attempt = ContextVar("_single_attempt", default=False)
