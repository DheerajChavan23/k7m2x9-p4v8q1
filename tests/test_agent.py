"""Unit tests for MovieAgent routing, Skill invocation, and multi-turn memory."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from src.agent import MovieAgent, SkillLoader
from tests.conftest import ScriptedChatModel


def test_skill_loader_detects_complex_recommendation_triggers() -> None:
    """Verify SkillLoader activates on comparative/hybrid triggers without false positives."""
    loader = SkillLoader("skills")
    assert loader.match_skill("Compare Christopher Nolan and Quentin Tarantino") is not None
    assert loader.match_skill("Find sci-fi movies like Inception") is not None
    assert loader.match_skill("Nolan vs Tarantino crime films") is not None
    assert loader.match_skill("Top rated Action movies from 2008") is None


def test_agent_executes_structured_search_and_persists_session(db_manager, test_settings) -> None:
    """Verify MovieAgent runs tool call, returns grounded sources, and saves turns."""
    llm = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_1",
                        "name": "structured_search",
                        "args": {"director": "Christopher Nolan", "limit": 5},
                    }
                ],
            ),
            AIMessage(
                content="Top Christopher Nolan picks: The Dark Knight (2008) and Inception (2010)."
            ),
        ]
    )
    agent = MovieAgent(db=db_manager, llm=llm, settings=test_settings)
    result = agent.run("Best Christopher Nolan movies?")

    assert result.tools_used == ["structured_search"]
    assert result.skill_used is None
    assert len(result.sources) == 3
    assert "Inception" in result.reply
    assert result.iterations == 2

    metrics_snap = agent.metrics.snapshot()
    assert metrics_snap["ai"]["tool_calls"]["structured_search"] == 1


def test_agent_invokes_skill_and_preserves_multiturn_context(db_manager, test_settings) -> None:
    """Verify hybrid skill triggers inject SKILL.md and multi-turn history flows into turn 2."""
    llm = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_sql",
                        "name": "structured_search",
                        "args": {"title": "Inception", "limit": 1},
                    },
                    {
                        "id": "tc_vec",
                        "name": "semantic_search",
                        "args": {"query_text": "dream subconscious heist", "limit": 3},
                    },
                ],
            ),
            AIMessage(content="Movies like Inception: Memento (2000) and Interstellar (2014)."),
            AIMessage(content="Here are more details about Memento (2000)."),
        ]
    )
    agent = MovieAgent(db=db_manager, llm=llm, settings=test_settings)

    turn1 = agent.run("Find sci-fi movies like Inception")
    assert turn1.skill_used == "complex_recommendation"
    assert set(turn1.tools_used) == {"structured_search", "semantic_search"}

    turn2 = agent.run("Tell me more about the first one", session_id=turn1.session_id)
    assert turn2.session_id == turn1.session_id
    assert "Memento" in turn2.reply


def test_agent_empty_tool_results_guardrail(db_manager, test_settings) -> None:
    """Verify MovieAgent overrides LLM hallucinations when tools return zero records."""
    llm = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_empty",
                        "name": "structured_search",
                        "args": {"genre": "Horror", "year": 2020, "limit": 5},
                    }
                ],
            ),
            AIMessage(content="1. **Fake Hallucinated Movie (2020)** - 8.5/10"),
        ]
    )
    agent = MovieAgent(db=db_manager, llm=llm, settings=test_settings)
    try:
        result = agent.run("Recommend horror movies from 2020")
        assert result.tools_used == ["structured_search"]
        assert result.sources == []
        assert "couldn't find any movies matching your request" in result.reply
        assert "Fake Hallucinated Movie" not in result.reply
    finally:
        agent.close()


def test_agent_routes_box_office_roi_skill_and_preserves_stats_reply(db_manager, test_settings) -> None:
    """Verify box_office_roi skill triggers and aggregated stats bypass empty-movie-source override."""
    loader = SkillLoader("skills")
    assert loader.match_skill("Which directors got the best return on budget in the 2000s?").name == "box_office_roi"

    llm = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_roi",
                        "name": "box_office_stats",
                        "args": {"group_by": "director", "min_films": 3, "limit": 3},
                    }
                ],
            ),
            AIMessage(
                content=(
                    "Christopher Nolan led with a median ROI of 5.16x (mean 4.89x) across 3 films. "
                    "1 film with unknown budget/revenue was excluded. Figures are nominal US dollars."
                )
            ),
        ]
    )
    agent = MovieAgent(db=db_manager, llm=llm, settings=test_settings)
    try:
        result = agent.run("Which directors got the best return on budget?")
        assert result.skill_used == "box_office_roi"
        assert result.tools_used == ["box_office_stats"]
        assert "5.16x" in result.reply
        assert "nominal US dollars" in result.reply
    finally:
        agent.close()
