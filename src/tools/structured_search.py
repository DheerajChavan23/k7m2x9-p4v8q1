"""Pydantic-validated structured SQLite catalog search tool (`structured_search`)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.services.database import DatabaseManager

TMDB_GENRES: tuple[str, ...] = (
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Foreign",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
)

_GENRE_CANONICAL_MAP: dict[str, str] = {g.lower(): g for g in TMDB_GENRES}

_ORDER_COLUMN_MAP: dict[str, str] = {
    "rating": "r.vote_average",
    "popularity": "m.popularity",
    "year": "m.release_year",
    "title": "m.title",
}


def _strip_empty_to_none(value: str | None) -> str | None:
    """Convert blank, whitespace-only, or stringified null strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"null", "none", "nil"}:
        return None
    return cleaned


def _coerce_nullish(value: Any) -> Any:
    """Convert empty or stringified null placeholders from small LLMs into None."""
    if isinstance(value, str) and value.strip().lower() in {"", "null", "none", "nil"}:
        return None
    return value


class SQLQueryInput(BaseModel):
    """Validated input schema for `structured_search`.

    Responsibilities:
        - Validate structured filter fields before building parameterized SQL.
        - Normalize genres and prevent empty-string filter bugs.
    """

    genre: str | None = Field(
        default=None,
        description=(
            "Single TMDB genre or comma-separated genres (e.g., 'Action' or "
            "'Action, Thriller'). Must be from the 20 TMDB genres."
        ),
    )
    cast: str | None = Field(
        default=None,
        description="Single actor name or comma-separated actor names to match.",
    )
    director: str | None = Field(
        default=None,
        description="Director name (case-insensitive partial match).",
    )
    title: str | None = Field(
        default=None,
        description="Movie title (case-insensitive match).",
    )
    year: int | None = Field(default=None, ge=1900, le=2100, description="Exact release year.")
    year_min: int | None = Field(default=None, ge=1900, le=2100, description="Minimum release year.")
    year_max: int | None = Field(default=None, ge=1900, le=2100, description="Maximum release year.")
    min_rating: float | None = Field(default=None, ge=0.0, le=10.0, description="Minimum TMDB vote_average.")
    max_rating: float | None = Field(default=None, ge=0.0, le=10.0, description="Maximum TMDB vote_average.")
    rating: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Exact TMDB vote_average (matched to 1 decimal place, e.g., 7.5).",
    )
    min_vote_count: int | None = Field(
        default=None,
        ge=0,
        description="Minimum vote count; defaults to 50 for top-ranked queries and 0 for exact lookups.",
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

    @field_validator(
        "year",
        "year_min",
        "year_max",
        "min_rating",
        "max_rating",
        "rating",
        "min_vote_count",
        mode="before",
    )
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

    @field_validator("order_by", mode="before")
    @classmethod
    def clean_order_by(cls, value: Any) -> Any:
        """Default order_by to 'rating' if null/empty placeholder is supplied."""
        cleaned = _coerce_nullish(value)
        return "rating" if cleaned is None else cleaned

    @field_validator("order_dir", mode="before")
    @classmethod
    def clean_order_dir(cls, value: Any) -> Any:
        """Default order_dir to 'DESC' if null/empty placeholder is supplied."""
        cleaned = _coerce_nullish(value)
        return "DESC" if cleaned is None else cleaned

    @field_validator("genre", "cast", "director", "title", mode="before")
    @classmethod
    def clean_strings(cls, value: Any) -> str | None:
        """Strip whitespace and normalize empty strings to None."""
        if isinstance(value, str):
            return _strip_empty_to_none(value)
        return value

    @field_validator("genre")
    @classmethod
    def validate_genres(cls, value: str | None) -> str | None:
        """Validate comma-separated genres against the exact 20 TMDB genres."""
        if value is None:
            return None
        parts = [p.strip() for p in value.split(",") if p.strip()]
        normalized: list[str] = []
        for part in parts:
            canonical = _GENRE_CANONICAL_MAP.get(part.lower())
            if not canonical:
                raise ValueError(
                    f"Unknown TMDB genre '{part}'. Valid genres: {', '.join(TMDB_GENRES)}"
                )
            normalized.append(canonical)
        return ", ".join(normalized) if normalized else None

    @model_validator(mode="after")
    def validate_ranges(self) -> "SQLQueryInput":
        """Reject inverted year or rating bounds so the LLM can self-correct."""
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
        genre_list = [g.strip() for g in params.genre.split(",") if g.strip()]
        placeholders = ", ".join("?" for _ in genre_list)
        where_clauses.append(
            f"""
            m.id IN (
                SELECT mg2.movie_id
                FROM movie_genres mg2
                JOIN genres g2 ON g2.id = mg2.genre_id
                WHERE LOWER(g2.name) IN ({placeholders})
                GROUP BY mg2.movie_id
                HAVING COUNT(DISTINCT LOWER(g2.name)) = ?
            )
            """
        )
        sql_params.extend(g.lower() for g in genre_list)
        sql_params.append(len(set(g.lower() for g in genre_list)))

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

    if params.rating is not None:
        where_clauses.append("ROUND(r.vote_average, 1) = ROUND(?, 1)")
        sql_params.append(params.rating)
    else:
        if params.min_rating is not None:
            where_clauses.append("r.vote_average >= ?")
            sql_params.append(params.min_rating)
        if params.max_rating is not None:
            where_clauses.append("r.vote_average <= ?")
            sql_params.append(params.max_rating)

    is_exact_lookup = any(
        (
            params.title is not None,
            params.rating is not None,
            params.max_rating is not None,
            params.order_dir == "ASC",
        )
    )
    effective_min_votes = (
        params.min_vote_count
        if params.min_vote_count is not None
        else (0 if is_exact_lookup else 50)
    )
    if effective_min_votes > 0:
        where_clauses.append("r.vote_count >= ?")
        sql_params.append(effective_min_votes)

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
    """Execute a parameterized SQLite catalog search with TTL caching.

    Args:
        db: Shared `DatabaseManager` instance.
        params: Validated `SQLQueryInput` filters.

    Returns:
        List of matching movie dictionaries ordered and capped by `params.limit`.
    """
    # Step 1: Check TTL cache using canonical serialized parameters
    cache_key = f"sql:{params.model_dump_json()}"
    if cache_key in db.tool_cache:
        return db.tool_cache[cache_key]

    # Step 2: Build parameterized WHERE clauses (strictly using `?` placeholders)
    where_sql, sql_params = _build_structured_where(params)

    # Step 3: Map validated sort column and direction from fixed allowlists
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

    # Step 4: Execute query and store in TTL cache
    results = db.execute_catalog_query(sql, tuple(sql_params))
    db.tool_cache[cache_key] = results
    return results
