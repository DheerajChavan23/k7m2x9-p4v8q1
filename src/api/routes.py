"""FastAPI APIRouter definitions for chat, movies, health, and metrics."""

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import ValidationError

from src.agent import MovieAgent
from src.observability import MetricsRegistry
from src.api.schemas import (
    ChatHistoryResponse,
    ChatRequest,
    ChatResponse,
    ChatSessionDeleteResponse,
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    MovieSearchResponse,
    MovieSource,
)
from langchain_core.language_models.chat_models import BaseChatModel

from src.services.database import DatabaseManager
from src.tools import SQLQueryInput, structured_search

router = APIRouter()

_LANDING_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Conversational Movie AI REST API</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      max-width: 720px;
      margin: 4rem auto;
      padding: 0 1.5rem;
      line-height: 1.6;
      color: #1f2937;
      background: #f9fafb;
    }
    .card {
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      padding: 2rem;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
    }
    h1 { margin-top: 0; font-size: 1.65rem; color: #111827; }
    h2 { font-size: 1.1rem; margin-top: 1.5rem; color: #374151; }
    ul { padding-left: 1.25rem; }
    li { margin: 0.5rem 0; }
    a { color: #2563eb; text-decoration: none; font-weight: 500; }
    a:hover { text-decoration: underline; }
    code { background: #f3f4f6; padding: 0.15rem 0.35rem; border-radius: 4px; font-size: 0.9em; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Conversational Movie AI REST API</h1>
    <p>
      Conversational movie assistant REST API backed by the TMDB 5000 dataset (1916-2017),
      combining deterministic SQLite queries, ChromaDB semantic plot search, and local Ollama LLM generation.
    </p>
    <h2>Quick Links</h2>
    <ul>
      <li><a href="/docs">Interactive API Docs (Swagger UI)</a> &mdash; test <code>/api/v1/chat</code> and movie endpoints</li>
      <li><a href="/redoc">API Reference (ReDoc)</a></li>
      <li><a href="/health">Health Check</a> &mdash; SQLite &amp; ChromaDB catalog status</li>
      <li><a href="/metrics">Observability Metrics</a> &mdash; rolling HTTP &amp; AI telemetry</li>
    </ul>
  </div>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def root() -> HTMLResponse:
    """Serve a lightweight landing page with quick links to API docs and health endpoints."""
    return HTMLResponse(content=_LANDING_HTML)


def get_db(request: Request) -> DatabaseManager:
    """Dependency returning the shared `DatabaseManager`."""
    return request.app.state.db


def get_agent(request: Request) -> MovieAgent:
    """Dependency returning the shared `MovieAgent`."""
    return request.app.state.agent


def get_llm(request: Request) -> BaseChatModel:
    """Dependency returning the shared LangChain `BaseChatModel`."""
    return request.app.state.llm


def get_metrics(request: Request) -> MetricsRegistry:
    """Dependency returning the shared `MetricsRegistry`."""
    return request.app.state.metrics


@router.post(
    "/api/v1/chat",
    response_model=ChatResponse,
    summary="Send a conversational movie query",
    description=(
        "Answer a movie question or recommendation request using hybrid SQLite + semantic "
        "retrieval and the local LLM. Omit `session_id` to start a new conversation, or "
        "reuse `session_id` for multi-turn follow-ups."
    ),
    responses={
        422: {"description": "Validation error (for example, empty or whitespace-only message)."},
        502: {"model": ErrorResponse, "description": "LLM execution failed."},
    },
    tags=["Chat"],
)
def chat(
    payload: ChatRequest,
    request: Request,
    agent: MovieAgent = Depends(get_agent),
    metrics: MetricsRegistry = Depends(get_metrics),
) -> ChatResponse:
    """Process a conversational movie query using the server-configured LLM provider."""
    trace_id = getattr(request.state, "trace_id", str(uuid.uuid4()))

    try:
        result = agent.run(
            message=payload.message,
            session_id=payload.session_id,
            trace_id=trace_id,
        )
    except Exception as exc:
        metrics.record_llm_call(error=True)
        raise HTTPException(status_code=502, detail=f"LLM execution failed: {exc}") from exc

    request.state.observability = {
        "tools_used": result.tools_used,
        "skill_used": result.skill_used,
        "source_count": len(result.sources),
        "iterations": result.iterations,
    }

    return ChatResponse(
        session_id=result.session_id,
        reply=result.reply,
        trace_id=result.trace_id,
    )


@router.get(
    "/api/v1/chat/{session_id}/history",
    response_model=ChatHistoryResponse,
    summary="Get conversation history",
    description="Return all persisted user and assistant turns for a conversation session.",
    responses={
        404: {"model": ErrorResponse, "description": "Chat session not found."},
    },
    tags=["Chat"],
)
def get_chat_history(
    session_id: str = Path(..., description="Session ID returned by `POST /api/v1/chat`."),
    database: DatabaseManager = Depends(get_db),
) -> ChatHistoryResponse:
    """Return persisted conversation turns for `session_id` from `sessions.db`."""
    messages = database.get_session_history(session_id)
    if not messages:
        raise HTTPException(
            status_code=404,
            detail=f"Chat session '{session_id}' not found.",
        )
    return ChatHistoryResponse(session_id=session_id, messages=messages)


@router.delete(
    "/api/v1/chat/sessions/{session_id}",
    response_model=ChatSessionDeleteResponse,
    summary="Delete a chat session",
    description="Remove all persisted messages and conversation memory for the given session ID.",
    responses={
        404: {"model": ErrorResponse, "description": "Chat session not found."},
    },
    tags=["Chat"],
)
def delete_chat_session(
    session_id: str = Path(..., description="Session ID to delete."),
    agent: MovieAgent = Depends(get_agent),
) -> ChatSessionDeleteResponse:
    """Clear a conversation's persisted history and LangGraph checkpoint memory."""
    deleted = agent.clear_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Chat session '{session_id}' not found.",
        )
    return ChatSessionDeleteResponse(session_id=session_id)


@router.get(
    "/api/v1/movies",
    response_model=MovieSearchResponse,
    summary="Search movies by structured filters",
    description=(
        "Query the normalized TMDB 5000 SQLite catalog directly using optional metadata filters, "
        "ordered by rating and vote count."
    ),
    responses={
        422: {"description": "Invalid filter value (for example, unrecognized TMDB genre)."},
    },
    tags=["Movies"],
)
def search_movies(
    genre: str | None = Query(
        default=None,
        description="TMDB genre or comma-separated genres (e.g., `Action` or `Action, Thriller`).",
    ),
    year: int | None = Query(default=None, ge=1900, le=2100, description="Exact release year (1916-2017)."),
    director: str | None = Query(default=None, description="Director name (case-insensitive partial match)."),
    actor: str | None = Query(default=None, description="Actor name or comma-separated actor names."),
    rating: float | None = Query(default=None, ge=0.0, le=10.0, description="Exact TMDB rating (matched to 1 decimal)."),
    min_rating: float | None = Query(default=None, ge=0.0, le=10.0, description="Minimum TMDB rating (0.0-10.0)."),
    max_rating: float | None = Query(default=None, ge=0.0, le=10.0, description="Maximum TMDB rating (0.0-10.0)."),
    order_by: str = Query(default="rating", description="Sort field: rating, popularity, year, or title."),
    order_dir: str = Query(default="DESC", description="Sort direction: ASC or DESC."),
    limit: int = Query(default=10, ge=1, le=20, description="Maximum number of movies to return (1-20)."),
    database: DatabaseManager = Depends(get_db),
) -> MovieSearchResponse:
    """Direct structured movie catalog search backed by parameterized SQLite."""
    try:
        effective_min_rating = rating if rating is not None else min_rating
        effective_max_rating = rating if rating is not None else max_rating
        params = SQLQueryInput(
            genre=genre,
            year=year,
            director=director,
            cast=actor,
            min_rating=effective_min_rating,
            max_rating=effective_max_rating,
            order_by=order_by,
            order_dir=order_dir,
            limit=limit,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=json.loads(exc.json())) from exc

    rows = structured_search(database, params)
    movies = [MovieSource.model_validate(row) for row in rows]
    return MovieSearchResponse(count=len(movies), movies=movies)


@router.get(
    "/api/v1/movies/{movie_id}",
    response_model=MovieSource,
    summary="Get movie details by ID",
    description="Return the full normalized movie record (title, year, genres, ratings, director, cast, overview).",
    responses={
        404: {"model": ErrorResponse, "description": "Movie ID not found."},
    },
    tags=["Movies"],
)
def get_movie_by_id(
    movie_id: int = Path(..., ge=1, description="TMDB movie ID (for example, `27205` for Inception)."),
    database: DatabaseManager = Depends(get_db),
) -> MovieSource:
    """Retrieve full normalized catalog record for a single movie ID."""
    sql = """
        SELECT
            m.id AS movie_id,
            m.title,
            m.release_year,
            m.overview,
            m.director,
            m.cast_members,
            m.popularity,
            r.vote_average,
            r.vote_count,
            COALESCE(GROUP_CONCAT(g.name, ', '), '') AS genres
        FROM movies m
        JOIN ratings r ON r.movie_id = m.id
        LEFT JOIN movie_genres mg ON mg.movie_id = m.id
        LEFT JOIN genres g ON g.id = mg.genre_id
        WHERE m.id = ?
        GROUP BY m.id
    """
    rows = database.execute_catalog_query(sql, (movie_id,))
    if not rows:
        raise HTTPException(status_code=404, detail=f"Movie ID {movie_id} not found.")
    return MovieSource.model_validate(rows[0])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check service and catalog health",
    description="Report SQLite movie count, ChromaDB vector count, and active LLM provider.",
    tags=["Observability"],
)
def health(
    database: DatabaseManager = Depends(get_db),
    llm: BaseChatModel = Depends(get_llm),
) -> HealthResponse:
    """Report SQLite catalog count, ChromaDB vector count, and active provider."""
    sqlite_count = database.get_catalog_movie_count()
    chroma_count = database.get_chroma_vector_count()
    status = "ok" if sqlite_count > 0 and chroma_count > 0 else "degraded"
    return HealthResponse(
        status=status,
        sqlite_movies=sqlite_count,
        chroma_vectors=chroma_count,
        active_provider="ollama",
    )


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Get HTTP and AI telemetry metrics",
    description="Return rolling HTTP request/latency metrics and AI tool/call counters.",
    tags=["Observability"],
)
def metrics_endpoint(
    metrics: MetricsRegistry = Depends(get_metrics),
) -> MetricsResponse:
    """Return rolling HTTP infra metrics and AI execution counters."""
    return MetricsResponse.model_validate(metrics.snapshot())
