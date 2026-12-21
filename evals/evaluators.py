"""Evaluation metric functions for tool accuracy, grounding, answer accuracy, efficiency, and latency."""

from __future__ import annotations

import re
from typing import Any

CITATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\*\*([^*()\n]{2,80}?)\s*\((\d{4})\)\*\*"),
    re.compile(r"\*\*([^*()\n]{2,80}?)\*\*\s*\((\d{4})\)"),
    re.compile(r"(?m)^\s*\d+\.\s+(?!\*\*)([^()\n]{2,80}?)\s*\((\d{4})\)"),
)
RATING_ON_LINE_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*/\s*10\b")
LEAK_PATTERN = re.compile(
    r'\{\s*"(?:name|movies)"\s*:|"\s*parameters\s*"\s*:\s*\{|\b(?:structured_search|semantic_search)\s*\('
)


def _normalize_title(title: str) -> str:
    """Normalize punctuation (middle dots, hyphens, colons) for grounded title matching."""
    cleaned = re.sub(r"[\u00b7\-–—:]", " ", title.lower())
    return " ".join(cleaned.split())


def extract_cited_movies(reply: str) -> list[tuple[str, int, str]]:
    """Extract `(normalized_title, year, line_text)` tuples for cited movies in `reply`."""
    found: list[tuple[str, int, str]] = []
    seen_spans: set[tuple[int, int]] = set()
    lines = reply.splitlines()

    def _line_for_pos(pos: int) -> str:
        idx = reply[:pos].count("\n")
        return lines[idx] if 0 <= idx < len(lines) else reply

    for pattern in CITATION_PATTERNS:
        for match in pattern.finditer(reply):
            span = match.span()
            if any(s <= span[0] < e or s < span[1] <= e for s, e in seen_spans):
                continue
            seen_spans.add(span)
            title = _normalize_title(match.group(1))
            year = int(match.group(2))
            found.append((title, year, _line_for_pos(span[0])))
    return found


def extract_cited_titles(reply: str) -> list[str]:
    """Extract normalized lowercase cited movie titles from an assistant reply."""
    return [title for title, _, _ in extract_cited_movies(reply)]


def has_raw_json_leak(reply: str) -> bool:
    """Return True if the assistant leaked raw JSON payloads or internal tool syntax."""
    return bool(LEAK_PATTERN.search(reply))


def evaluate_tool_selection(expected_tools: list[str], actual_tools: list[str]) -> bool:
    """Check whether expected retrieval tools were invoked."""
    expected_set = set(expected_tools)
    actual_set = set(actual_tools)
    if not expected_set:
        return actual_set == set()
    return expected_set.issubset(actual_set)


def evaluate_skill_sequence(
    expected_skill: str | None,
    turn_skills: list[str | None],
) -> bool:
    """Evaluate skill activation across all turns in a test case."""
    if not turn_skills:
        return False
    if expected_skill is None:
        return all(skill is None for skill in turn_skills)
    return expected_skill in turn_skills


def evaluate_grounding(
    reply: str,
    sources: list[dict[str, Any]],
    expect_sources: bool,
) -> bool:
    """Verify cited titles, years, and ratings match `sources` with no JSON/tool leaks."""
    if has_raw_json_leak(reply):
        return False

    sources_by_title = {_normalize_title(str(src["title"])): src for src in sources}
    cited = extract_cited_movies(reply)

    if not expect_sources:
        return all(title in sources_by_title for title, _, _ in cited)

    if not cited:
        reply_norm = _normalize_title(reply)
        return any(title in reply_norm for title in sources_by_title)

    for title, year, line in cited:
        src = sources_by_title.get(title)
        if src is None:
            return False
        if src.get("release_year") is not None and int(src["release_year"]) != year:
            return False
        rating_match = RATING_ON_LINE_PATTERN.search(line)
        if rating_match and src.get("vote_average") is not None:
            cited_rating = float(rating_match.group(1))
            actual_rating = float(src["vote_average"])
            if abs(cited_rating - actual_rating) > 0.1:
                return False
    return True


def evaluate_answer_accuracy(
    reply: str,
    sources: list[dict[str, Any]],
    expected_titles: list[str] | None,
    *,
    expected_any_titles: list[str] | None = None,
    grounding_ok: bool = True,
    expected_tools: list[str] | None = None,
    actual_tools: list[str] | None = None,
) -> bool:
    """Verify answer accuracy: grounded, respects empty-tool routing, and cites expected titles."""
    if not grounding_ok:
        return False
    if expected_tools is not None and len(expected_tools) == 0 and actual_tools:
        return False

    source_titles = {_normalize_title(str(src["title"])) for src in sources}
    reply_norm = _normalize_title(reply)

    if expected_titles:
        for expected in expected_titles:
            norm = _normalize_title(expected)
            if norm not in source_titles or norm not in reply_norm:
                return False

    if expected_any_titles:
        if not any(
            _normalize_title(title) in source_titles and _normalize_title(title) in reply_norm
            for title in expected_any_titles
        ):
            return False

    return True


def evaluate_tool_efficiency(
    total_iterations: int,
    num_turns: int = 1,
    max_per_turn: int = 3,
) -> bool:
    """Check that total reasoning iterations stayed within budget across all turns."""
    return num_turns <= total_iterations <= (max_per_turn * num_turns)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = int(idx)
    high = min(low + 1, len(ordered) - 1)
    frac = idx - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * frac, 2)
