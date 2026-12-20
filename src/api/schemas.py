"""Pydantic request and response models for the FastAPI REST API."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class MovieSource(BaseModel):
    """Grounded movie record returned in chat sources and movie endpoints.

    Responsibilities:
        - Represent normalized catalog metadata and optional similarity score.
    """

    movie_id: int
    title: str
    release_year: int | None = None
    overview: str = ""
    director: str | None = None
    cast_members: str = ""
    popularity: float | None = None
    vote_average: float
    vote_count: int
    genres: str = ""
    similarity_score: float | None = None


class ErrorResponse(BaseModel):
    """Standard error payload returned for 4xx/5xx HTTP exceptions."""

    detail: str = Field(..., description="Human-readable error explanation.")


class ChatRequest(BaseModel):
    """Request payload for `POST /api/v1/chat`."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"message": "What are the top rated Christopher Nolan movies?"},
                {
                    "session_id": "39a904c8-e433-4aaf-bcc6-27530cacc8ae",
                    "message": "Tell me more about the first one.",
                },
            ]
        }
    )

    session_id: str | None = Field(
        default=None,
        description="Existing conversation session ID; omit to start a new session.",
    )
    message: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=2000),
    ] = Field(..., description="Natural-language movie question or recommendation request.")


class ChatResponse(BaseModel):
    """Response payload for `POST /api/v1/chat`."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "39a904c8-e433-4aaf-bcc6-27530cacc8ae",
                    "reply": "Here are the top-rated Christopher Nolan movies:\n1. **The Dark Knight (2008)** - 8.2/10",
                    "trace_id": "c240f659-cdc6-4a12-b9f7-0b71e2dcc290",
                }
            ]
        }
    )

    session_id: str = Field(..., description="Session ID to pass in follow-up turns.")
    reply: str = Field(..., description="Grounded natural-language response from the movie agent.")
    trace_id: str = Field(..., description="Correlation ID for logs, metrics, and Langfuse traces.")


class ChatHistoryMessage(BaseModel):
    """Single persisted turn returned by `GET /api/v1/chat/{session_id}/history`.

    Responsibilities:
        - Expose stored role, content, tools_used, skill_used, and timestamp.
    """

    id: int
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    tools_used: list[str] = Field(default_factory=list)
    skill_used: str | None = None
    created_at: str


class ChatHistoryResponse(BaseModel):
    """Session history payload for `GET /api/v1/chat/{session_id}/history`.

    Responsibilities:
        - Return ordered conversation turns for a given session_id.
    """

    session_id: str
    messages: list[ChatHistoryMessage]


class ChatSessionDeleteResponse(BaseModel):
    """Response payload for `DELETE /api/v1/chat/sessions/{session_id}`."""

    status: Literal["deleted"] = "deleted"
    session_id: str


class MovieSearchResponse(BaseModel):
    """Response payload for `GET /api/v1/movies`.

    Responsibilities:
        - Return structured movie matches and total returned count.
    """

    count: int
    movies: list[MovieSource]


class HealthResponse(BaseModel):
    """Response payload for `GET /health`.

    Responsibilities:
        - Report catalog SQLite count, ChromaDB vector count, and active LLM provider.
    """

    status: Literal["ok", "degraded"]
    sqlite_movies: int
    chroma_vectors: int
    active_provider: str


class MetricsResponse(BaseModel):
    """Response payload for `GET /metrics`.

    Responsibilities:
        - Expose rolling HTTP infra metrics and AI execution counters.
    """

    http: dict[str, Any]
    ai: dict[str, Any]
