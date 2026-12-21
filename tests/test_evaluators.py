"""Unit tests for evaluation grounding, leak detection, and answer accuracy checks."""

from __future__ import annotations

from evals.evaluators import evaluate_answer_accuracy, evaluate_grounding


def test_grounding_catches_alternate_citation_formats_and_rating_hallucinations() -> None:
    """Verify **Title** (YYYY), numbered lists, and wrong ratings/years fail grounding."""
    sources = [
        {"title": "WALL·E", "release_year": 2008, "vote_average": 7.8},
        {"title": "Snatch", "release_year": 2000, "vote_average": 7.7},
    ]

    assert evaluate_grounding("1. **WALL-E (2008)** - 7.8/10", sources, expect_sources=True)
    assert not evaluate_grounding("**The Fighter** (2010) - 7.2/10", sources, expect_sources=True)
    assert not evaluate_grounding("1. Iron Man (2008)", sources, expect_sources=True)
    assert not evaluate_grounding("1. **Snatch (2000)** - 7.5/10", sources, expect_sources=True)
    assert not evaluate_grounding("1. **Snatch (2001)** - 7.7/10", sources, expect_sources=True)


def test_grounding_rejects_json_and_tool_syntax_leaks() -> None:
    """Verify raw JSON dumps and internal tool names fail grounding."""
    sources = [{"title": "Inception", "release_year": 2010, "vote_average": 8.1}]
    assert not evaluate_grounding('{"movies": []}', sources, expect_sources=True)
    assert not evaluate_grounding(
        'Try structured_search(genre="Action")', sources, expect_sources=False
    )


def test_answer_accuracy_checks_expected_titles_in_sources_and_reply() -> None:
    """Verify expected_titles must appear in both retrieved sources and final reply."""
    sources = [{"title": "Snatch", "release_year": 2000, "vote_average": 7.7}]
    assert not evaluate_answer_accuracy(
        "The movie is Snatch (2000).",
        sources,
        ["Lock, Stock and Two Smoking Barrels"],
    )
    assert evaluate_answer_accuracy(
        "The movie is **Snatch (2000)**.",
        sources,
        ["Snatch"],
    )


def test_answer_accuracy_enforces_grounding_no_tool_routing_and_any_titles() -> None:
    """Verify acc fails on ungrounded replies, unexpected tool calls, and mismatched any-titles."""
    sources = [{"title": "Catch Me If You Can", "release_year": 2002, "vote_average": 7.7}]

    # Ungrounded reply fails accuracy even when expected_titles is omitted or present
    assert not evaluate_answer_accuracy(
        "The movie is **Catch Me If You Can (2002)**.",
        sources,
        None,
        grounding_ok=False,
    )

    # Unexpected tool invocation when expected_tools == [] fails accuracy
    assert not evaluate_answer_accuracy(
        "Hello! How can I help?",
        [],
        None,
        grounding_ok=True,
        expected_tools=[],
        actual_tools=["structured_search"],
    )
    assert evaluate_answer_accuracy(
        "Hello! How can I help?",
        [],
        None,
        grounding_ok=True,
        expected_tools=[],
        actual_tools=[],
    )

    # expected_any_titles passes on any valid match and rejects unrelated titles like Gladiator
    spielberg_post_2000 = ["Catch Me If You Can", "Minority Report", "Lincoln"]
    assert evaluate_answer_accuracy(
        "1. **Catch Me If You Can (2002)**",
        sources,
        None,
        expected_any_titles=spielberg_post_2000,
    )
    assert not evaluate_answer_accuracy(
        "1. **Gladiator (2000)**",
        [{"title": "Gladiator", "release_year": 2000, "vote_average": 7.9}],
        None,
        expected_any_titles=spielberg_post_2000,
    )
