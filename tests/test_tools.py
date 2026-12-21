"""Unit tests for ETL parsing, Pydantic tool validation, SQLite & Chroma queries."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from scripts.ingest import extract_director, extract_top_cast
from src.tools import (
    BoxOfficeStatsInput,
    SQLQueryInput,
    VectorQueryInput,
    _build_chroma_where,
    box_office_stats,
    count_structured_matches,
    execute_tool_call,
    semantic_search,
    structured_search,
)


def test_dd_mm_yyyy_date_parsing() -> None:
    """Verify TMDB DD-MM-YYYY release_date parsing handles valid and missing dates."""
    series = pd.Series(["19-05-2007", "10-12-2009", None, "invalid-date"])
    years = pd.to_datetime(series, dayfirst=True, errors="coerce").dt.year
    assert int(years.iloc[0]) == 2007
    assert int(years.iloc[1]) == 2009
    assert pd.isna(years.iloc[2])
    assert pd.isna(years.iloc[3])


def test_extract_director_and_top_cast() -> None:
    """Verify JSON parsing of director and top-5 billed cast members."""
    crew_json = '[{"job": "Producer", "name": "Emma Thomas"}, {"job": "Director", "name": "Christopher Nolan"}]'
    cast_json = (
        '[{"name": "A1"}, {"name": "A2"}, {"name": "A3"}, '
        '{"name": "A4"}, {"name": "A5"}, {"name": "A6"}]'
    )
    assert extract_director(crew_json) == "Christopher Nolan"
    assert extract_director("[]") is None
    assert extract_top_cast(cast_json, limit=5) == "A1, A2, A3, A4, A5"
    assert extract_top_cast(None) == ""


def test_structured_search_single_and_multi_genre(db_manager) -> None:
    """Verify parameterized SQL filtering works for single and comma-separated genres."""
    action_thrillers = structured_search(
        db_manager,
        SQLQueryInput(genre="Action, Thriller", order_by="rating", order_dir="DESC", limit=5),
    )
    titles = {m["title"] for m in action_thrillers}
    assert {"Inception", "The Dark Knight"}.issubset(titles)
    assert "Forrest Gump" not in titles


def test_structured_search_cast_director_and_year_bounds(db_manager) -> None:
    """Verify comma-separated cast, director, and year range filtering."""
    nolan_scifi = structured_search(
        db_manager,
        SQLQueryInput(
            director="Christopher Nolan",
            genre="Science Fiction",
            year_min=2010,
            year_max=2015,
        ),
    )
    assert [m["title"] for m in nolan_scifi] == ["Inception", "Interstellar"]

    dicaprio_hardy = structured_search(
        db_manager,
        SQLQueryInput(cast="Leonardo DiCaprio, Tom Hardy"),
    )
    assert len(dicaprio_hardy) == 1
    assert dicaprio_hardy[0]["title"] == "Inception"


def test_sql_input_validation_and_empty_string_hygiene() -> None:
    """Verify invalid genres raise ValidationError and empty strings normalize to None."""
    cleaned = SQLQueryInput(genre="", director="  ", title="Inception")
    assert cleaned.genre is None
    assert cleaned.director is None
    assert cleaned.title == "Inception"

    with pytest.raises(ValidationError):
        SQLQueryInput(genre="SciFiTypo")


def test_semantic_search_hydration_and_where_filters(db_manager) -> None:
    """Verify semantic search hydrates SQLite metadata and builds valid Chroma `where`."""
    where_single = _build_chroma_where(VectorQueryInput(query_text="space travel", year_min=2010))
    assert where_single == {"release_year": {"$gte": 2010}}

    where_multi = _build_chroma_where(
        VectorQueryInput(query_text="space travel", year_min=2000, min_rating=8.0)
    )
    assert "$and" in where_multi

    results = semantic_search(
        db_manager,
        VectorQueryInput(query_text="dream subconscious heist", year_min=2005, limit=3),
    )
    assert results
    assert results[0]["title"] == "Inception"
    assert "similarity_score" in results[0]


def test_execute_tool_call_handles_invalid_json(db_manager) -> None:
    """Verify invalid JSON arguments return a structured error instead of crashing."""
    records, err = execute_tool_call(db_manager, "structured_search", "{bad json")
    assert records == []
    assert err is not None


def test_nullish_coercion_and_multi_director_search(db_manager) -> None:
    """Verify stringified null placeholders coerce cleanly and comma-separated directors match."""
    sql_params = SQLQueryInput(
        genre="null",
        year="null",
        year_min="",
        min_rating="none",
        limit="null",
        director="Christopher Nolan, Quentin Tarantino",
    )
    assert sql_params.genre is None
    assert sql_params.year is None
    assert sql_params.min_rating is None
    assert sql_params.limit == 3

    vec_params = VectorQueryInput(
        query_text="lonely robot",
        year_min="null",
        year_max="none",
        min_rating="",
        limit="null",
    )
    assert vec_params.year_min is None
    assert vec_params.year_max is None
    assert vec_params.min_rating is None
    assert vec_params.limit == 3

    results = structured_search(db_manager, sql_params)
    directors = {m["director"] for m in results}
    assert {"Christopher Nolan", "Quentin Tarantino"}.issubset(directors)


def test_exact_rating_max_rating_and_count_matches(db_manager) -> None:
    """Verify exact rating (min==max), max_rating bounds, 'and' director splitting, and cache copies."""
    exact = structured_search(
        db_manager,
        SQLQueryInput(director="Christopher Nolan", min_rating=8.1, max_rating=8.1, limit=5),
    )
    assert {m["title"] for m in exact} == {"Inception", "Interstellar"}

    # Mutating a returned row must not corrupt the cached value
    exact[0]["title"] = "MUTATED"
    exact_again = structured_search(
        db_manager,
        SQLQueryInput(director="Christopher Nolan", min_rating=8.1, max_rating=8.1, limit=5),
    )
    assert {m["title"] for m in exact_again} == {"Inception", "Interstellar"}

    bounded = structured_search(
        db_manager,
        SQLQueryInput(min_rating=8.1, max_rating=8.2, order_by="rating", order_dir="ASC", limit=5),
    )
    assert all(8.1 <= m["vote_average"] <= 8.2 for m in bounded)

    and_directors = structured_search(
        db_manager,
        SQLQueryInput(director="Christopher Nolan and Quentin Tarantino", limit=10),
    )
    assert {"Christopher Nolan", "Quentin Tarantino"}.issubset(
        {m["director"] for m in and_directors}
    )

    total = count_structured_matches(db_manager, SQLQueryInput(limit=1))
    assert total == 6


def test_inverted_year_and_rating_ranges_raise_validation_error() -> None:
    """Verify inverted min/max year or rating bounds fail validation cleanly."""
    with pytest.raises(ValidationError):
        SQLQueryInput(year=2000, year_min=1999)

    with pytest.raises(ValidationError):
        SQLQueryInput(year_min=2005, year_max=1999)

    with pytest.raises(ValidationError):
        SQLQueryInput(min_rating=8.5, max_rating=7.0)

    with pytest.raises(ValidationError):
        VectorQueryInput(query_text="space survival", year_min=2010, year_max=2000)


def test_box_office_stats_excludes_zeros_and_computes_median_mean(db_manager) -> None:
    """Verify box_office_stats excludes zero-budget films, enforces min_films, and computes median/mean ROI."""
    stats = box_office_stats(
        db_manager,
        BoxOfficeStatsInput(group_by="director", min_films=3, limit=5),
    )
    assert stats["excluded_count"] == 1
    assert stats["included_films"] == 5
    assert len(stats["results"]) == 1
    nolan = stats["results"][0]
    assert nolan["group"] == "Christopher Nolan"
    assert nolan["film_count"] == 3
    assert nolan["median_roi"] == 5.16
    assert nolan["mean_roi"] == 4.89


def test_zero_placeholders_coerce_to_none_across_tools() -> None:
    """Verify '0' / 0 placeholders from small LLMs coerce cleanly to None/defaults."""
    vec = VectorQueryInput(query_text="lonely robot", year_min="0", year_max=0, min_rating="0", limit="0")
    assert vec.year_min is None
    assert vec.year_max is None
    assert vec.min_rating is None
    assert vec.limit == 3

    sql = SQLQueryInput(year="0", year_min=0, year_max="0.0", min_rating="0", limit="0")
    assert sql.year is None
    assert sql.year_min is None
    assert sql.year_max is None
    assert sql.min_rating is None
    assert sql.limit == 3

    roi = BoxOfficeStatsInput(year_from="0", year_to=0, min_films="0", limit="0")
    assert roi.year_from is None
    assert roi.year_to is None
    assert roi.min_films == 3
    assert roi.limit == 5


def test_semantic_search_rejects_nullish_query_text() -> None:
    """Verify None and nullish strings for query_text are rejected cleanly."""
    for bad in (None, "", "   ", "null", "None"):
        with pytest.raises(ValidationError):
            VectorQueryInput(query_text=bad)


def test_semantic_search_space_aware_similarity_and_include(db_manager, monkeypatch) -> None:
    """Verify `include=['distances']` is passed and similarity matches l2 vs cosine space."""
    seen_calls: list[dict] = []
    collection = db_manager.get_chroma_collection()
    original_query = collection.query

    def spying_query(**kwargs):
        seen_calls.append(kwargs)
        return original_query(**kwargs)

    monkeypatch.setattr(collection, "query", spying_query)

    # Default (no metadata -> l2): distance d -> 1 / (1 + d)
    db_manager.tool_cache.clear()
    l2_rows = semantic_search(db_manager, VectorQueryInput(query_text="dream heist", limit=1))
    assert seen_calls[-1]["include"] == ["distances"]
    assert len(l2_rows) == 1
    assert l2_rows[0]["similarity_score"] < 1.0

    # Cosine space: distance 0.25 -> similarity 0.75
    db_manager.tool_cache.clear()
    monkeypatch.setattr(collection, "metadata", {"hnsw:space": "cosine"}, raising=False)
    monkeypatch.setattr(
        collection,
        "query",
        lambda **kwargs: {"ids": [[str(l2_rows[0]["movie_id"])]], "distances": [[0.25]]},
    )
    cos_rows = semantic_search(db_manager, VectorQueryInput(query_text="dream heist", limit=1))
    assert cos_rows[0]["similarity_score"] == 0.75


def test_semantic_search_handles_hnsw_runtime_error(db_manager, monkeypatch) -> None:
    """Verify HNSW RuntimeError under tight metadata filters degrades to [] instead of crashing."""
    db_manager.tool_cache.clear()
    collection = db_manager.get_chroma_collection()

    def failing_query(**_kwargs):
        raise RuntimeError("Cannot return the results in a contiguous 2D array")

    monkeypatch.setattr(collection, "query", failing_query)
    rows = semantic_search(db_manager, VectorQueryInput(query_text="obscure dream", year_min=2016, limit=3))
    assert rows == []

