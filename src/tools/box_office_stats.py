"""Pydantic-validated box office ROI aggregation tool (`box_office_stats`)."""

from __future__ import annotations

import copy
import statistics
from collections import defaultdict
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator, model_validator

from src.services.database import DatabaseManager
from src.tools.base import SanitizedToolInput, build_genre_filter_sql, normalize_genres


class BoxOfficeStatsInput(SanitizedToolInput):
    """Validated input schema for `box_office_stats`."""

    _DEFAULT_FIELDS: ClassVar[dict[str, Any]] = {
        "limit": 5,
        "min_films": 3,
        "group_by": "director",
    }

    year_from: int | None = Field(default=None, ge=1900, le=2100, description="Start release year (inclusive).")
    year_to: int | None = Field(default=None, ge=1900, le=2100, description="End release year (inclusive).")
    group_by: Literal["director", "genre", "year"] = Field(
        default="director",
        description="Grouping dimension: 'director', 'genre', or 'year'.",
    )
    min_films: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Minimum number of films with valid budget and revenue required to rank a group.",
    )
    genres: str | None = Field(
        default=None,
        description="Optional TMDB genre or comma-separated genres to filter films before grouping.",
    )
    limit: int = Field(default=5, ge=1, le=20, description="Maximum ranked groups to return (1-20).")

    @field_validator("group_by", mode="before")
    @classmethod
    def lowercase_group_by(cls, value: Any) -> Any:
        """Normalize group_by strings to lowercase."""
        return value.lower() if isinstance(value, str) else value

    @field_validator("genres")
    @classmethod
    def validate_genres(cls, value: str | None) -> str | None:
        """Validate comma-separated genres against canonical TMDB genres."""
        return normalize_genres(value)

    @model_validator(mode="after")
    def validate_year_bounds(self) -> "BoxOfficeStatsInput":
        """Reject inverted year bounds."""
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError(
                f"year_from ({self.year_from}) cannot be greater than year_to ({self.year_to})."
            )
        return self


def box_office_stats(db: DatabaseManager, params: BoxOfficeStatsInput) -> dict[str, Any]:
    """Compute nominal box office ROI statistics in Python from one parameterized SQL query."""
    cache_key = f"roi:{params.model_dump_json()}"
    if cache_key in db.tool_cache:
        return copy.deepcopy(db.tool_cache[cache_key])

    where_clauses: list[str] = []
    sql_params: list[Any] = []

    if params.year_from is not None:
        where_clauses.append("m.release_year >= ?")
        sql_params.append(params.year_from)
    if params.year_to is not None:
        where_clauses.append("m.release_year <= ?")
        sql_params.append(params.year_to)
    if params.genres:
        clause, g_params = build_genre_filter_sql(params.genres)
        where_clauses.append(clause)
        sql_params.extend(g_params)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    if params.group_by == "genre":
        sql = f"""
            SELECT
                g.name AS group_key,
                m.id AS movie_id,
                m.title,
                m.release_year,
                m.budget,
                m.revenue
            FROM movies m
            JOIN movie_genres mg ON mg.movie_id = m.id
            JOIN genres g ON g.id = mg.genre_id
            {where_sql}
        """
    else:
        group_col = "m.director" if params.group_by == "director" else "m.release_year"
        sql = f"""
            SELECT
                {group_col} AS group_key,
                m.id AS movie_id,
                m.title,
                m.release_year,
                m.budget,
                m.revenue
            FROM movies m
            {where_sql}
        """

    rows = db.execute_catalog_query(sql, tuple(sql_params))

    excluded_movie_ids: set[int] = set()
    included_movie_ids: set[int] = set()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        movie_id = int(row["movie_id"])
        budget = row.get("budget")
        revenue = row.get("revenue")
        group_key = row.get("group_key")

        if budget is None or revenue is None or int(budget) <= 0 or int(revenue) <= 0:
            excluded_movie_ids.add(movie_id)
            continue
        if group_key is None or str(group_key).strip() == "":
            excluded_movie_ids.add(movie_id)
            continue

        included_movie_ids.add(movie_id)
        roi = float(revenue) / float(budget)
        grouped[str(group_key).strip()].append(
            {
                "title": row["title"],
                "release_year": row["release_year"],
                "budget": int(budget),
                "revenue": int(revenue),
                "roi": roi,
            }
        )

    ranked_rows: list[dict[str, Any]] = []
    for group_name, films in grouped.items():
        if len(films) < params.min_films:
            continue
        rois = [f["roi"] for f in films]
        best = max(films, key=lambda f: f["roi"])
        ranked_rows.append(
            {
                "group": group_name,
                "film_count": len(films),
                "median_roi": round(statistics.median(rois), 2),
                "mean_roi": round(statistics.mean(rois), 2),
                "total_revenue_usd": sum(f["revenue"] for f in films),
                "total_budget_usd": sum(f["budget"] for f in films),
                "top_roi_film": f"{best['title']} ({best['release_year']}) [{round(best['roi'], 2)}x]",
            }
        )

    ranked_rows.sort(
        key=lambda r: (r["median_roi"], r["film_count"], r["total_revenue_usd"]),
        reverse=True,
    )
    top_results = ranked_rows[: params.limit]

    payload = {
        "results": top_results,
        "count": len(top_results),
        "group_by": params.group_by,
        "min_films": params.min_films,
        "included_films": len(included_movie_ids),
        "excluded_count": len(excluded_movie_ids),
        "currency_note": "Figures are nominal US dollars (not adjusted for inflation).",
    }
    db.tool_cache[cache_key] = copy.deepcopy(payload)
    return payload
