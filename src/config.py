"""Application configuration and structured JSON logging setup.

Loads runtime settings from environment variables or a local `.env` file
using Pydantic `BaseSettings`, and configures structured JSON logging for
request tracing and observability.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`.

    Responsibilities:
        - Store LLM provider credentials, endpoints, and default model names.
        - Store filesystem paths for SQLite catalog, ChromaDB, and chat history DBs.
        - Provide cache, timeout, logging, and optional Langfuse settings.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"

    CATALOG_DB_PATH: str = "data/catalog/movies.db"
    CHROMA_PATH: str = "data/catalog/chroma"
    CHAT_DB_PATH: str = "data/chat/sessions.db"
    SKILLS_DIR: str = "skills"

    LOG_LEVEL: str = "INFO"
    LLM_TIMEOUT_SECONDS: int = 30
    TOOL_CACHE_TTL_SECONDS: int = 300
    TOOL_CACHE_MAXSIZE: int = 256

    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"


class JsonFormatter(logging.Formatter):
    """Format Python log records as single-line JSON payloads.

    Responsibilities:
        - Serialize standard log fields (timestamp, level, logger, message).
        - Preserve structured observability extras (trace_id, latency_ms, etc.).
    """

    _RESERVED_KEYS = {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
    }

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record into a JSON string.

        Args:
            record: Standard Python logging record.

        Returns:
            A single-line JSON-formatted log string.
        """
        # Step 1: Build base structured payload
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Step 2: Attach any custom structured extra attributes
        for key, value in record.__dict__.items():
            if key not in self._RESERVED_KEYS and not key.startswith("_"):
                payload[key] = value

        # Step 3: Include exception trace when present
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with structured JSON output to stdout.

    Args:
        level: Desired logging level name (e.g., "INFO", "DEBUG").
    """
    # Step 1: Resolve root logger and clear duplicate handlers
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.handlers.clear()

    # Step 2: Attach stream handler with JSON formatter
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root_logger.addHandler(handler)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Returns:
        Singleton application Settings object.
    """
    return Settings()
