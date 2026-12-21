"""Shared Pydantic sanitization base class and TMDB genre helpers for agent tools."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, model_validator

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
_NULLISH_STRINGS: frozenset[str] = frozenset({"", "null", "none", "nil"})
_ZERO_STRINGS: frozenset[str] = frozenset({"0", "0.0"})


def _is_zero_value(value: Any) -> bool:
    """Return True if `value` is a numeric or stringified zero placeholder."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)) and value == 0:
        return True
    return isinstance(value, str) and value.strip() in _ZERO_STRINGS


class SanitizedToolInput(BaseModel):
    """Base model that normalizes LLM placeholder values (`""`, `"null"`, `"0"`) cleanly."""

    _ZERO_AS_NONE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"year", "year_min", "year_max", "year_from", "year_to", "min_rating"}
    )
    _DEFAULT_FIELDS: ClassVar[dict[str, Any]] = {}

    @model_validator(mode="before")
    @classmethod
    def sanitize_llm_inputs(cls, data: Any) -> Any:
        """Strip whitespace, coerce nullish/zero placeholders, and apply field defaults."""
        if not isinstance(data, dict):
            return data

        cleaned = dict(data)
        for field_name, raw_val in list(cleaned.items()):
            val = raw_val.strip() if isinstance(raw_val, str) else raw_val
            if isinstance(val, str) and val.lower() in _NULLISH_STRINGS:
                val = None
            if field_name in cls._ZERO_AS_NONE_FIELDS and _is_zero_value(val):
                val = None
            if field_name in cls._DEFAULT_FIELDS and (val is None or _is_zero_value(val)):
                val = cls._DEFAULT_FIELDS[field_name]
            cleaned[field_name] = val
        return cleaned


def normalize_genres(value: str | None) -> str | None:
    """Validate comma-separated genres against the exact 20 canonical TMDB genres."""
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


def build_genre_filter_sql(genres_csv: str) -> tuple[str, list[Any]]:
    """Build parameterized SQL subquery matching films containing ALL specified genres."""
    genre_list = [g.strip() for g in genres_csv.split(",") if g.strip()]
    placeholders = ", ".join("?" for _ in genre_list)
    clause = f"""
        m.id IN (
            SELECT mg2.movie_id
            FROM movie_genres mg2
            JOIN genres g2 ON g2.id = mg2.genre_id
            WHERE LOWER(g2.name) IN ({placeholders})
            GROUP BY mg2.movie_id
            HAVING COUNT(DISTINCT LOWER(g2.name)) = ?
        )
    """
    params: list[Any] = [g.lower() for g in genre_list]
    params.append(len(set(g.lower() for g in genre_list)))
    return clause, params
