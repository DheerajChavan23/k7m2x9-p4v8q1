"""Pydantic-validated semantic plot & keyword search tool (`semantic_search`)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from src.services.database import DatabaseManager


def _coerce_nullish(value: Any) -> Any:
    """Convert empty or stringified null placeholders from small LLMs into None."""
    if isinstance(value, str) and value.strip().lower() in {"", "null", "none", "nil"}:
        return None
    return value


class VectorQueryInput(BaseModel):
    """Validated input schema for `semantic_search`.

    Responsibilities:
        - Validate semantic plot/theme query text and optional metadata filters.
    """

    query_text: str = Field(
        ...,
        min_length=2,
        description="Natural-language plotline, theme, mood, or scene description.",
    )
    year_min: int | None = Field(default=None, ge=1900, le=2100, description="Minimum release year.")
    year_max: int | None = Field(default=None, ge=1900, le=2100, description="Maximum release year.")
    min_rating: float | None = Field(default=None, ge=0.0, le=10.0, description="Minimum TMDB vote_average.")
    limit: int = Field(default=3, ge=1, le=20, description="Maximum results (1-20; default 3).")

    @field_validator("year_min", "year_max", "min_rating", mode="before")
    @classmethod
    def clean_optional_numbers(cls, value: Any) -> Any:
        """Normalize stringified null/empty values to None."""
        return _coerce_nullish(value)

    @field_validator("limit", mode="before")
    @classmethod
    def clean_limit(cls, value: Any) -> Any:
        """Default limit to 3 if null/empty placeholder is supplied."""
        cleaned = _coerce_nullish(value)
        return 3 if cleaned is None else cleaned

    @field_validator("query_text", mode="before")
    @classmethod
    def clean_query_text(cls, value: Any) -> str:
        """Trim surrounding whitespace from semantic query text."""
        if isinstance(value, str):
            return value.strip()
        return str(value)

    @model_validator(mode="after")
    def validate_year_range(self) -> "VectorQueryInput":
        """Reject inverted year bounds so the LLM can self-correct."""
        if (
            self.year_min is not None
            and self.year_max is not None
            and self.year_min > self.year_max
        ):
            raise ValueError(
                f"year_min ({self.year_min}) cannot be greater than year_max ({self.year_max})."
            )
        return self


def _build_chroma_where(params: VectorQueryInput) -> dict[str, Any] | None:
    """Build a ChromaDB metadata `where` filter from optional constraints."""
    clauses: list[dict[str, Any]] = []
    if params.year_min is not None:
        clauses.append({"release_year": {"$gte": params.year_min}})
    if params.year_max is not None:
        clauses.append({"release_year": {"$lte": params.year_max}})
        if params.year_min is None:
            clauses.append({"release_year": {"$gt": 0}})
    if params.min_rating is not None:
        clauses.append({"vote_average": {"$gte": params.min_rating}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def semantic_search(db: DatabaseManager, params: VectorQueryInput) -> list[dict[str, Any]]:
    """Run semantic plot/theme similarity search in ChromaDB and hydrate from SQLite.

    Args:
        db: Shared `DatabaseManager` instance.
        params: Validated `VectorQueryInput` query and metadata filters.

    Returns:
        List of hydrated movie dictionaries ordered by semantic similarity.
    """
    # Step 1: Check TTL cache
    cache_key = f"vec:{params.model_dump_json()}"
    if cache_key in db.tool_cache:
        return db.tool_cache[cache_key]

    # Step 2: Query ChromaDB collection with optional metadata filter
    collection = db.get_chroma_collection()
    where_filter = _build_chroma_where(params)
    query_kwargs: dict[str, Any] = {
        "query_texts": [params.query_text],
        "n_results": params.limit,
    }
    if where_filter is not None:
        query_kwargs["where"] = where_filter

    chroma_res = collection.query(**query_kwargs)
    raw_ids = (chroma_res.get("ids") or [[]])[0]
    raw_distances = (chroma_res.get("distances") or [[]])[0]

    if not raw_ids:
        db.tool_cache[cache_key] = []
        return []

    # Step 3: Hydrate full movie metadata from SQLite using parameterized IN clause
    movie_ids = [int(mid) for mid in raw_ids]
    placeholders = ", ".join("?" for _ in movie_ids)
    sql = f"""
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
        WHERE m.id IN ({placeholders})
        GROUP BY m.id
    """
    hydrated_rows = db.execute_catalog_query(sql, tuple(movie_ids))
    by_id = {int(row["movie_id"]): row for row in hydrated_rows}

    # Step 4: Reconstruct ranked list preserving ChromaDB semantic order
    ranked_results: list[dict[str, Any]] = []
    for idx, mid in enumerate(movie_ids):
        row = by_id.get(mid)
        if not row:
            continue
        distance = float(raw_distances[idx]) if idx < len(raw_distances) else 0.0
        similarity = round(1.0 / (1.0 + max(0.0, distance)), 4)
        row_copy = dict(row)
        row_copy["similarity_score"] = similarity
        ranked_results.append(row_copy)

    db.tool_cache[cache_key] = ranked_results
    return ranked_results
