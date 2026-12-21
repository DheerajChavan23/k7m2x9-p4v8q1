"""Pydantic-validated structured SQLite catalog search tool (`structured_search`)."""

from __future__ import annotations

import re
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator, model_validator

from src.services.database import DatabaseManager
from src.tools.base import (
    TMDB_GENRES,
    SanitizedToolInput,
    build_genre_filter_sql,
    normalize_genres,
)

_ORDER_COLUMN_MAP: dict[str, str] = {
    "rating": "r.vote_average",
    "popularity": "m.popularity",
    "year": "m.release_year",
    "title": "m.title",
}


class SQLQueryInput(SanitizedToolInput):
    """Validated input schema for `structured_search`."""

    _DEFAULT_FIELDS: ClassVar[dict[str, Any]] = {
        "limit": 3,
        "order_by": "rating",
        "order_dir": "DESC",
    }

    genre: str | None = Field(
        default=None,
        description=(
            "Single TMDB genre or comma-separated genres (matched with AND, e.g., "
            "'Action, Thriller'). Must be from the 20 TMDB genres."
        ),
    )
    cast: str | None = Field(
        default=None,
        description="Single actor or comma-separated actors (matched with AND).",
    )
    director: str | None = Field(
        default=None,
        description=(
            "Director name or comma-separated directors (matched with OR, e.g., "
            "'Christopher Nolan, Quentin Tarantino')."
        ),
    )
    title: str | None = Field(
        default=None,
        description="Movie title (case-insensitive match).",
    )
    year: int | None = Field(default=None, ge=1900, le=2100, description="Exact release year.")
    year_min: int | None = Field(default=None, ge=1900, le=2100, description="Minimum release year.")
    year_max: int | None = Field(default=None, ge=1900, le=2100, description="Maximum release year.")
    min_rating: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Minimum TMDB vote_average (use for 'more than', 'above', 'at least').",
    )
    max_rating: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Maximum TMDB vote_average (use for 'below', 'at most'; set equal to min_rating for exact rating).",
    )
    order_by: Literal["rating", "popularity", "year", "title"] = Field(
        default="rating",
        description="Sort field: rating, popularity, year, or title.",
    )
    order_dir: Literal["ASC", "DESC"] = Field(
        default="DESC",
        description="Sort direction: ASC or DESC.",
    )
    limit: int = Field(default=3, ge=1, le=20, description="Maximum results (1-20; default 3).")

    @field_validator("genre")
    @classmethod
    def validate_genres(cls, value: str | None) -> str | None:
        """Validate comma-separated genres against the exact 20 TMDB genres."""
        return normalize_genres(value)

    @model_validator(mode="after")
    def validate_ranges(self) -> "SQLQueryInput":
        """Reject conflicting or inverted year/rating bounds."""
        if self.year is not None and (self.year_min is not None or self.year_max is not None):
            raise ValueError("Specify either `year` or `year_min`/`year_max`, not both.")
        if (
            self.year_min is not None
            and self.year_max is not None
            and self.year_min > self.year_max
        ):
            raise ValueError(
                f"year_min ({self.year_min}) cannot be greater than year_max ({self.year_max})."
            )
        if (
            self.min_rating is not None
            and self.max_rating is not None
            and self.min_rating > self.max_rating
        ):
            raise ValueError(
                f"min_rating ({self.min_rating}) cannot be greater than max_rating ({self.max_rating})."
            )
        return self


def _normalize_title_expr(column_sql: str) -> str:
    """Return a SQL expression that normalizes middle dots and hyphens to spaces."""
    return f"REPLACE(REPLACE(LOWER({column_sql}), '·', ' '), '-', ' ')"


def _normalize_title_term(value: str) -> str:
    """Normalize middle dots and hyphens in a user-supplied title search term."""
    return " ".join(value.lower().replace("·", " ").replace("-", " ").split())


def _build_structured_where(params: SQLQueryInput) -> tuple[str, list[Any]]:
    """Build parameterized WHERE SQL and bound parameter list for `SQLQueryInput`."""
    where_clauses: list[str] = []
    sql_params: list[Any] = []

    if params.genre:
        clause, g_params = build_genre_filter_sql(params.genre)
        where_clauses.append(clause)
        sql_params.extend(g_params)

    if params.cast:
        actor_list = [a.strip() for a in params.cast.split(",") if a.strip()]
        for actor in actor_list:
            where_clauses.append("LOWER(COALESCE(m.cast_members, '')) LIKE ?")
            sql_params.append(f"%{actor.lower()}%")

    if params.director:
        directors = [
            d.strip()
            for d in re.split(r",|\band\b|&", params.director, flags=re.IGNORECASE)
            if d.strip()
        ]
        if len(directors) == 1:
            where_clauses.append("LOWER(COALESCE(m.director, '')) LIKE ?")
            sql_params.append(f"%{directors[0].lower()}%")
        elif directors:
            or_clauses = " OR ".join("LOWER(COALESCE(m.director, '')) LIKE ?" for _ in directors)
            where_clauses.append(f"({or_clauses})")
            sql_params.extend(f"%{d.lower()}%" for d in directors)

    if params.title:
        norm_term = _normalize_title_term(params.title)
        where_clauses.append(
            f"(LOWER(m.title) LIKE ? OR {_normalize_title_expr('m.title')} LIKE ?)"
        )
        sql_params.append(f"%{params.title.lower()}%")
        sql_params.append(f"%{norm_term}%")

    if params.year is not None:
        where_clauses.append("m.release_year = ?")
        sql_params.append(params.year)
    else:
        if params.year_min is not None:
            where_clauses.append("m.release_year >= ?")
            sql_params.append(params.year_min)
        if params.year_max is not None:
            where_clauses.append("m.release_year <= ?")
            sql_params.append(params.year_max)

    is_exact_rating = (
        params.min_rating is not None
        and params.max_rating is not None
        and params.min_rating == params.max_rating
    )
    if is_exact_rating:
        where_clauses.append("ROUND(r.vote_average, 1) = ROUND(?, 1)")
        sql_params.append(params.min_rating)
    else:
        if params.min_rating is not None:
            where_clauses.append("r.vote_average >= ?")
            sql_params.append(params.min_rating)
        if params.max_rating is not None:
            where_clauses.append("r.vote_average <= ?")
            sql_params.append(params.max_rating)

    # Keep vote_count >= 50 as an internal noise guard for top-ranked DESC discovery only
    is_exact_lookup = any(
        (
            params.title is not None,
            is_exact_rating,
            params.max_rating is not None,
            params.order_dir == "ASC",
        )
    )
    if not is_exact_lookup:
        where_clauses.append("r.vote_count >= ?")
        sql_params.append(50)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    return where_sql, sql_params


def count_structured_matches(db: DatabaseManager, params: SQLQueryInput) -> int:
    """Count total catalog rows matching `params` ignoring `limit`."""
    cache_key = f"sql_count:{params.model_dump_json()}"
    if cache_key in db.tool_cache:
        return int(db.tool_cache[cache_key])

    where_sql, sql_params = _build_structured_where(params)
    sql = f"""
        SELECT COUNT(*) AS total_matches
        FROM movies m
        JOIN ratings r ON r.movie_id = m.id
        {where_sql}
    """
    rows = db.execute_catalog_query(sql, tuple(sql_params))
    total = int(rows[0]["total_matches"]) if rows else 0
    db.tool_cache[cache_key] = total
    return total


def structured_search(db: DatabaseManager, params: SQLQueryInput) -> list[dict[str, Any]]:
    """Execute a parameterized SQLite catalog search with defensive TTL caching."""
    cache_key = f"sql:{params.model_dump_json()}"
    if cache_key in db.tool_cache:
        return [dict(row) for row in db.tool_cache[cache_key]]

    where_sql, sql_params = _build_structured_where(params)
    order_col = _ORDER_COLUMN_MAP[params.order_by]
    order_dir = "ASC" if params.order_dir == "ASC" else "DESC"

    if params.title:
        order_clause = (
            f"ORDER BY (LOWER(m.title) = ? OR {_normalize_title_expr('m.title')} = ?) DESC, "
            f"{order_col} {order_dir}, r.vote_count DESC"
        )
        sql_params.append(params.title.lower())
        sql_params.append(_normalize_title_term(params.title))
    else:
        order_clause = f"ORDER BY {order_col} {order_dir}, r.vote_count DESC"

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
        {where_sql}
        GROUP BY m.id
        {order_clause}
        LIMIT ?
    """
    sql_params.append(params.limit)

    results = db.execute_catalog_query(sql, tuple(sql_params))
    db.tool_cache[cache_key] = [dict(row) for row in results]
    return [dict(row) for row in results]
