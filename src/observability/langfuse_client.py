"""Langfuse observability integration for LangChain/LangGraph callbacks."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from src.config import Settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _init_langfuse_client(public_key: str, secret_key: str, host: str) -> Any:
    """Initialize and register the Langfuse client once per credential tuple."""
    from langfuse import Langfuse

    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
    )


def get_langfuse_handler(
    settings: Settings,
    *,
    session_id: str | None = None,
    trace_id: str | None = None,
    tags: list[str] | None = None,
) -> Any | None:
    """Return a Langfuse `CallbackHandler` when credentials are configured, else `None`."""
    if not (settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY):
        return None
    try:
        from langfuse.langchain import CallbackHandler

        _init_langfuse_client(
            settings.LANGFUSE_PUBLIC_KEY,
            settings.LANGFUSE_SECRET_KEY,
            settings.LANGFUSE_HOST,
        )
        normalized_trace_id = trace_id.replace("-", "") if trace_id else None
        return CallbackHandler(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            trace_context={"trace_id": normalized_trace_id} if normalized_trace_id else None,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Failed to initialize Langfuse CallbackHandler: %s", exc)
        return None
