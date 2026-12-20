"""FastAPI application entrypoint, lifespan management, middleware, and router mounting."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from src.agent import MovieAgent
from src.api.routes import router as api_router
from src.config import Settings, get_settings, setup_logging
from src.observability import MetricsRegistry
from src.services.database import DatabaseManager

logger = logging.getLogger("movie_ai.api")


def create_app(
    settings: Settings | None = None,
    db: DatabaseManager | None = None,
    llm: BaseChatModel | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance.

    Args:
        settings: Optional Settings override (useful in tests).
        db: Optional pre-built `DatabaseManager` override (useful in tests).
        llm: Optional pre-built `BaseChatModel` override (useful in tests).

    Returns:
        Configured `FastAPI` application.
    """
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        """Initialize logging, observability, database, chat model, and MovieAgent."""
        # Step 1: Configure structured JSON logging
        setup_logging(app_settings.LOG_LEVEL)

        # Step 2: Initialize shared application state once at startup
        database = db or DatabaseManager(settings=app_settings)
        chat_model = llm or ChatOllama(
            model=app_settings.OLLAMA_MODEL,
            base_url=app_settings.OLLAMA_BASE_URL,
            temperature=0.0,
        )
        metrics = MetricsRegistry()

        fastapi_app.state.settings = app_settings
        fastapi_app.state.db = database
        fastapi_app.state.llm = chat_model
        fastapi_app.state.metrics = metrics
        fastapi_app.state.agent = MovieAgent(
            db=database,
            llm=chat_model,
            settings=app_settings,
            metrics=metrics,
        )

        logger.info(
            "Application started",
            extra={
                "active_provider": "ollama",
                "sqlite_movies": database.get_catalog_movie_count(),
            },
        )
        yield
        fastapi_app.state.agent.close()

    fastapi_app = FastAPI(
        title="Conversational Movie AI REST API",
        description=(
            "Conversational movie assistant REST API backed by the TMDB 5000 dataset (1916-2017), "
            "combining deterministic SQLite queries, ChromaDB semantic plot search, and local Ollama LLM generation."
        ),
        version="1.0.0",
        openapi_tags=[
            {"name": "Chat", "description": "Multi-turn conversational movie Q&A and session management."},
            {"name": "Movies", "description": "Direct structured lookup and filtering over the movie catalog."},
            {"name": "Observability", "description": "Service health checks and rolling HTTP/AI telemetry."},
        ],
        lifespan=lifespan,
    )

    @fastapi_app.middleware("http")
    async def trace_and_log_middleware(request: Request, call_next: Any) -> Response:
        """Attach `X-Trace-ID` header, record HTTP metrics, and emit structured JSON logs."""
        trace_id = request.headers.get("X-Trace-ID") or str(uuid.uuid4())
        request.state.trace_id = trace_id
        request.state.observability = {}
        start = time.perf_counter()

        response: Response = await call_next(request)

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Trace-ID"] = trace_id

        metrics: MetricsRegistry | None = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.record_http_request(status_code=response.status_code, latency_ms=latency_ms)

        obs = getattr(request.state, "observability", {})
        logger.info(
            "HTTP request completed",
            extra={
                "trace_id": trace_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "tools_used": obs.get("tools_used", []),
                "skill_used": obs.get("skill_used"),
                "source_count": obs.get("source_count", 0),
                "iterations": obs.get("iterations", 0),
            },
        )
        return response

    fastapi_app.include_router(api_router)
    return fastapi_app


app = create_app()
