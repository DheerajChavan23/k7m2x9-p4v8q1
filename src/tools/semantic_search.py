"""Pydantic-validated semantic plot & keyword search tool (`semantic_search`)."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from pydantic import Field, model_validator

from src.services.database import DatabaseManager
from src.tools.base import SanitizedToolInput

logger = logging.getLogger(__name__)


class VectorQueryInput(SanitizedToolInput):
    """Validated input schema for `semantic_search`."""

    _DEFAULT_FIELDS: ClassVar[dict[str, Any]] = {"limit": 3}

    query_text: str = Field(
        ...,
        min_length=2,
        description="Natural-language plotline, theme, mood, or scene description.",
    )
    year_min: int | None = Field(default=None, ge=1900, le=2100, description="Minimum release year.")
    year_max: int | None = Field(default=None, ge=1900, le=2100, description="Maximum release year.")
    min_rating: float | None = Field(default=None, ge=0.0, le=10.0, description="Minimum TMDB vote_average.")
    limit: int = Field(default=3, ge=1, le=20, description="Maximum results (1-20; default 3).")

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
    """Run semantic plot/theme similarity search in ChromaDB and hydrate from SQLite."""
    cache_key = f"vec:{params.model_dump_json()}"
    if cache_key in db.tool_cache:
        return [dict(row) for row in db.tool_cache[cache_key]]

    collection = db.get_chroma_collection()
    where_filter = _build_chroma_where(params)
    query_kwargs: dict[str, Any] = {
        "query_texts": [params.query_text],
        "n_results": params.limit,
        # Fetch only distances alongside always-returned ids; SQLite is the source of truth.
        "include": ["distances"],
    }
    if where_filter is not None:
        query_kwargs["where"] = where_filter

    try:
        chroma_res = collection.query(**query_kwargs)
    except RuntimeError as exc:
        # Selective metadata filters can match fewer candidates than HNSW expects for n_results.
        logger.warning("ChromaDB HNSW query failed (%s); returning empty result set.", exc)
        return []

    raw_ids = (chroma_res.get("ids") or [[]])[0]
    raw_distances = (chroma_res.get("distances") or [[]])[0]

    if not raw_ids:
        db.tool_cache[cache_key] = []
        return []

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

    # Match similarity transform to the collection's distance metric (`cosine` vs default `l2`).
    space = (getattr(collection, "metadata", None) or {}).get("hnsw:space", "l2")

    ranked_results: list[dict[str, Any]] = []
    for idx, mid in enumerate(movie_ids):
        row = by_id.get(mid)
        if not row:
            continue
        distance = float(raw_distances[idx]) if idx < len(raw_distances) else 0.0
        if space == "cosine":
            similarity = round(max(0.0, 1.0 - distance), 4)
        else:
            # Squared L2 distance -> monotonic (0, 1] similarity score.
            similarity = round(1.0 / (1.0 + max(0.0, distance)), 4)
        row_copy = dict(row)
        row_copy["similarity_score"] = similarity
        ranked_results.append(row_copy)

    db.tool_cache[cache_key] = [dict(row) for row in ranked_results]
    return ranked_results
