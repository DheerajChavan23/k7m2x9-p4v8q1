"""Tool registry, schema export, and validated execution dispatcher."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool

from src.services.database import DatabaseManager
from src.tools.base import SanitizedToolInput, TMDB_GENRES
from src.tools.box_office_stats import BoxOfficeStatsInput, box_office_stats
from src.tools.semantic_search import VectorQueryInput, _build_chroma_where, semantic_search
from src.tools.structured_search import (
    SQLQueryInput,
    count_structured_matches,
    structured_search,
)

__all__ = [
    "BoxOfficeStatsInput",
    "SQLQueryInput",
    "SanitizedToolInput",
    "TMDB_GENRES",
    "VectorQueryInput",
    "_build_chroma_where",
    "box_office_stats",
    "build_langchain_tools",
    "count_structured_matches",
    "execute_tool_call",
    "semantic_search",
    "structured_search",
]


def execute_tool_call(
    db: DatabaseManager,
    tool_name: str,
    arguments_json: str,
) -> tuple[list[dict[str, Any]], str | None]:
    """Validate tool arguments with Pydantic and execute the requested tool.

    Args:
        db: Shared `DatabaseManager` instance.
        tool_name: Name of the tool (`"structured_search"` or `"semantic_search"`).
        arguments_json: Raw JSON arguments string from the LLM tool call.

    Returns:
        Tuple of `(results_list, error_message_or_none)`.
    """
    # Step 1: Parse JSON arguments safely
    try:
        raw_args = json.loads(arguments_json) if arguments_json else {}
        if not isinstance(raw_args, dict):
            return [], "Tool arguments must decode to a JSON object."
    except json.JSONDecodeError as exc:
        return [], f"Invalid JSON tool arguments: {exc}"

    # Step 2: Validate and dispatch to the matching tool function
    try:
        if tool_name == "structured_search":
            validated = SQLQueryInput.model_validate(raw_args)
            return structured_search(db, validated), None
        if tool_name == "semantic_search":
            validated_vec = VectorQueryInput.model_validate(raw_args)
            return semantic_search(db, validated_vec), None
        if tool_name == "box_office_stats":
            validated_roi = BoxOfficeStatsInput.model_validate(raw_args)
            return box_office_stats(db, validated_roi).get("results", []), None
        return [], f"Unknown tool '{tool_name}'."
    except Exception as exc:
        return [], f"Tool validation or execution failed: {exc}"


def build_langchain_tools(db: DatabaseManager) -> list[StructuredTool]:
    """Create LangChain `StructuredTool` instances bound to `db`."""

    def _run_structured(**kwargs: Any) -> str:
        params = SQLQueryInput.model_validate(kwargs)
        results = structured_search(db, params)
        total_matches = count_structured_matches(db, params)
        return json.dumps(
            {
                "results": results,
                "count": len(results),
                "total_matches": total_matches,
            }
        )

    def _run_semantic(**kwargs: Any) -> str:
        params = VectorQueryInput.model_validate(kwargs)
        results = semantic_search(db, params)
        return json.dumps({"results": results, "count": len(results)})

    def _run_box_office(**kwargs: Any) -> str:
        params = BoxOfficeStatsInput.model_validate(kwargs)
        return json.dumps(box_office_stats(db, params))

    return [
        StructuredTool.from_function(
            func=_run_structured,
            name="structured_search",
            description=(
                "Search the normalized TMDB 5000 SQLite catalog using structured "
                "filters (genre, cast, director, title, year/year_min/year_max, "
                "min_rating/max_rating, sorting). Omit unused parameters."
            ),
            args_schema=SQLQueryInput,
        ),
        StructuredTool.from_function(
            func=_run_semantic,
            name="semantic_search",
            description=(
                "Semantic search over movie plots and thematic keywords in ChromaDB. "
                "Best for abstract vibes, story premises, moods, or plot similarity, "
                "optionally bounded by year_min, year_max, or min_rating."
            ),
            args_schema=VectorQueryInput,
        ),
        StructuredTool.from_function(
            func=_run_box_office,
            name="box_office_stats",
            description=(
                "Compute box office return-on-budget (ROI = revenue / budget) stats "
                "grouped by director, genre, or year, excluding 0/missing figures and "
                "returning median ROI, mean ROI, film counts, and excluded_count."
            ),
            args_schema=BoxOfficeStatsInput,
        ),
    ]
