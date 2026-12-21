"""Offline pytest fixtures using in-memory SQLite, mocked ChromaDB, and scripted LLM."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.config import Settings
from src.main import create_app
from src.services.database import DatabaseManager, init_catalog_schema, init_chat_schema


class MockChromaCollection:
    """In-memory mock of ChromaDB collection for deterministic offline tests.

    Responsibilities:
        - Store sample movie documents and metadata.
        - Return ranked IDs/distances matching query keywords and `where` filters.
    """

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def count(self) -> int:
        return len(self.records)

    def query(
        self,
        query_texts: list[str],
        n_results: int = 10,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        query_tokens = set(query_texts[0].lower().split())
        candidates: list[tuple[int, float, dict[str, Any]]] = []

        for rec in self.records:
            if where and not self._matches_where(rec, where):
                continue
            doc_tokens = set(rec["document"].lower().split())
            overlap = len(query_tokens & doc_tokens)
            distance = round(max(0.05, 1.0 - (overlap * 0.3)), 4)
            candidates.append((rec["movie_id"], distance, rec))

        candidates.sort(key=lambda item: (item[1], -item[2]["vote_average"]))
        top = candidates[:n_results]
        return {
            "ids": [[str(item[0]) for item in top]],
            "distances": [[item[1] for item in top]],
        }

    @staticmethod
    def _matches_where(rec: dict[str, Any], where: dict[str, Any]) -> bool:
        clauses = where["$and"] if "$and" in where else [where]
        for clause in clauses:
            for field, cond in clause.items():
                val = rec.get(field, 0)
                if "$gte" in cond and val < cond["$gte"]:
                    return False
                if "$lte" in cond and val > cond["$lte"]:
                    return False
                if "$gt" in cond and val <= cond["$gt"]:
                    return False
        return True


class ScriptedChatModel(BaseChatModel):
    """Deterministic offline LangChain `BaseChatModel` for unit & API tests."""

    scripted_responses: list[AIMessage] = []
    recorded_calls: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_calls.append({"messages": messages})
        if self.scripted_responses:
            ai_msg = self.scripted_responses.pop(0)
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        last_msg = messages[-1]
        if isinstance(last_msg, ToolMessage):
            payload = json.loads(str(last_msg.content))
            titles = [
                f"{m['title']} ({m['release_year']}) - {m['vote_average']}/10"
                for m in payload.get("results", [])[:3]
            ]
            reply = (
                "Here are grounded picks from the catalog: " + "; ".join(titles)
                if titles
                else "No matching movies were found in the TMDB 5000 catalog (1916-2017)."
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

        user_text = str(last_msg.content).lower()
        if user_text in {"hi", "hello", "hey"}:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Hello! Ask me for any movie recommendation from 1916-2017."
                        )
                    )
                ]
            )
        if "dream" in user_text or "subconscious" in user_text:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "tc_vec_1",
                                    "name": "semantic_search",
                                    "args": {"query_text": "dreams subconscious heist", "limit": 3},
                                }
                            ],
                        )
                    )
                ]
            )
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc_auto_1",
                                "name": "structured_search",
                                "args": {"genre": "Action", "limit": 3},
                            }
                        ],
                    )
                )
            ]
        )


SAMPLE_MOVIES: list[dict[str, Any]] = [
    {
        "movie_id": 27205,
        "title": "Inception",
        "release_year": 2010,
        "overview": "A thief steals corporate secrets through dream-sharing subconscious technology.",
        "director": "Christopher Nolan",
        "cast_members": "Leonardo DiCaprio, Joseph Gordon-Levitt, Ellen Page, Tom Hardy, Ken Watanabe",
        "popularity": 167.5,
        "budget": 160000000,
        "revenue": 825532764,
        "vote_average": 8.1,
        "vote_count": 13752,
        "genres": ["Action", "Thriller", "Science Fiction", "Mystery", "Adventure"],
        "keywords": ["dream", "subconscious", "heist", "mind bending"],
    },
    {
        "movie_id": 155,
        "title": "The Dark Knight",
        "release_year": 2008,
        "overview": "Batman faces the Joker who unleashes chaos on Gotham City.",
        "director": "Christopher Nolan",
        "cast_members": "Christian Bale, Heath Ledger, Aaron Eckhart, Michael Caine, Maggie Gyllenhaal",
        "popularity": 187.3,
        "budget": 185000000,
        "revenue": 1004558444,
        "vote_average": 8.2,
        "vote_count": 12002,
        "genres": ["Drama", "Action", "Crime", "Thriller"],
        "keywords": ["dc comics", "crime fighter", "vigilante"],
    },
    {
        "movie_id": 680,
        "title": "Pulp Fiction",
        "release_year": 1994,
        "overview": "Interweaving stories of Los Angeles hitmen, a gangster's wife, and a boxer.",
        "director": "Quentin Tarantino",
        "cast_members": "John Travolta, Samuel L. Jackson, Uma Thurman, Bruce Willis, Ving Rhames",
        "popularity": 121.4,
        "budget": 8000000,
        "revenue": 213928762,
        "vote_average": 8.3,
        "vote_count": 8428,
        "genres": ["Thriller", "Crime"],
        "keywords": ["hitman", "nonlinear", "briefcase"],
    },
    {
        "movie_id": 157336,
        "title": "Interstellar",
        "release_year": 2014,
        "overview": "Explorers travel through a wormhole in space to ensure humanity's survival.",
        "director": "Christopher Nolan",
        "cast_members": "Matthew McConaughey, Anne Hathaway, Jessica Chastain, Michael Caine, Matt Damon",
        "popularity": 724.2,
        "budget": 165000000,
        "revenue": 675120017,
        "vote_average": 8.1,
        "vote_count": 10867,
        "genres": ["Adventure", "Drama", "Science Fiction"],
        "keywords": ["space", "wormhole", "time dilation", "survival"],
    },
    {
        "movie_id": 13,
        "title": "Forrest Gump",
        "release_year": 1994,
        "overview": "A kind-hearted man witnesses and influences defining historical events.",
        "director": "Robert Zemeckis",
        "cast_members": "Tom Hanks, Robin Wright, Gary Sinise, Mykelti Williamson, Sally Field",
        "popularity": 138.1,
        "budget": 55000000,
        "revenue": 677945399,
        "vote_average": 8.2,
        "vote_count": 7927,
        "genres": ["Comedy", "Drama", "Romance"],
        "keywords": ["vietnam", "destiny", "running"],
    },
    {
        "movie_id": 129,
        "title": "Spirited Away",
        "release_year": 2001,
        "overview": "A young girl enters a magical world of spirits and must rescue her parents.",
        "director": "Hayao Miyazaki",
        "cast_members": "Rumi Hiiragi, Miyu Irino, Mari Natsuki, Takashi Naito, Yasuko Sawaguchi",
        "popularity": 118.9,
        "budget": 0,
        "revenue": 274925095,
        "vote_average": 8.3,
        "vote_count": 3840,
        "genres": ["Fantasy", "Adventure", "Animation", "Family"],
        "keywords": ["spirit world", "bathhouse", "magic"],
    },
]


@pytest.fixture()
def test_settings() -> Settings:
    """Provide isolated test Settings."""
    return Settings(
        OLLAMA_BASE_URL="http://localhost:11434/v1",
        OLLAMA_MODEL="llama3.2",
        SKILLS_DIR="skills",
        TOOL_CACHE_TTL_SECONDS=60,
        TOOL_CACHE_MAXSIZE=64,
        LANGFUSE_PUBLIC_KEY="",
        LANGFUSE_SECRET_KEY="",
    )


@pytest.fixture()
def catalog_conn() -> sqlite3.Connection:
    """Create and seed an in-memory SQLite catalog DB."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_catalog_schema(conn)

    genre_map: dict[str, int] = {}
    genre_id = 1
    for m in SAMPLE_MOVIES:
        conn.execute(
            """
            INSERT INTO movies (
                id, title, release_year, overview, director, cast_members, popularity, budget, revenue
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                m["movie_id"],
                m["title"],
                m["release_year"],
                m["overview"],
                m["director"],
                m["cast_members"],
                m["popularity"],
                m["budget"],
                m["revenue"],
            ),
        )
        conn.execute(
            "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (?, ?, ?)",
            (m["movie_id"], m["vote_average"], m["vote_count"]),
        )
        for g_name in m["genres"]:
            if g_name not in genre_map:
                conn.execute("INSERT INTO genres (id, name) VALUES (?, ?)", (genre_id, g_name))
                genre_map[g_name] = genre_id
                genre_id += 1
            conn.execute(
                "INSERT INTO movie_genres (movie_id, genre_id) VALUES (?, ?)",
                (m["movie_id"], genre_map[g_name]),
            )
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture()
def chat_conn() -> sqlite3.Connection:
    """Create an in-memory SQLite chat sessions DB."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    init_chat_schema(conn)
    yield conn
    conn.close()


@pytest.fixture()
def mock_chroma() -> MockChromaCollection:
    """Create a deterministic mock ChromaDB collection from SAMPLE_MOVIES."""
    records = [
        {
            "movie_id": m["movie_id"],
            "release_year": m["release_year"],
            "vote_average": m["vote_average"],
            "document": f"Plot: {m['overview']}\nThemes & Keywords: {', '.join(m['keywords'])}",
        }
        for m in SAMPLE_MOVIES
    ]
    return MockChromaCollection(records)


@pytest.fixture()
def db_manager(
    test_settings: Settings,
    catalog_conn: sqlite3.Connection,
    chat_conn: sqlite3.Connection,
    mock_chroma: MockChromaCollection,
) -> DatabaseManager:
    """Provide a fully isolated in-memory DatabaseManager."""
    return DatabaseManager(
        settings=test_settings,
        catalog_conn=catalog_conn,
        chat_conn=chat_conn,
        chroma_collection=mock_chroma,
    )


@pytest.fixture()
def scripted_llm() -> ScriptedChatModel:
    """Provide a fresh ScriptedChatModel instance."""
    return ScriptedChatModel()


@pytest.fixture()
def client(
    test_settings: Settings,
    db_manager: DatabaseManager,
    scripted_llm: ScriptedChatModel,
) -> TestClient:
    """Provide a FastAPI TestClient wired to in-memory DBs and mocked LLM."""
    app = create_app(settings=test_settings, db=db_manager, llm=scripted_llm)
    with TestClient(app) as test_client:
        yield test_client
