"""SQLite (catalog and chat) and ChromaDB database service.

Provides schema initialization, connection management, chat session persistence,
vector store access, and a bounded TTL cache for tool queries.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import chromadb
from cachetools import TTLCache

from src.config import Settings, get_settings

CATALOG_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS movies (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    release_year INTEGER,
    overview TEXT,
    director TEXT,
    cast_members TEXT,
    popularity REAL,
    budget INTEGER,
    revenue INTEGER
);

CREATE TABLE IF NOT EXISTS genres (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS movie_genres (
    movie_id INTEGER NOT NULL,
    genre_id INTEGER NOT NULL,
    PRIMARY KEY (movie_id, genre_id),
    FOREIGN KEY (movie_id) REFERENCES movies(id) ON DELETE CASCADE,
    FOREIGN KEY (genre_id) REFERENCES genres(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ratings (
    movie_id INTEGER PRIMARY KEY,
    vote_average REAL NOT NULL,
    vote_count INTEGER NOT NULL,
    FOREIGN KEY (movie_id) REFERENCES movies(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_movies_title ON movies(title COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_movies_release_year ON movies(release_year);
CREATE INDEX IF NOT EXISTS idx_movies_director ON movies(director COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_genres_name ON genres(name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_ratings_vote_average ON ratings(vote_average DESC);
"""

CHAT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    tools_used TEXT,
    skill_used TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id, id);
"""


def init_catalog_schema(conn: sqlite3.Connection) -> None:
    """Create normalized movie catalog tables and indexes if absent.

    Args:
        conn: Open SQLite connection to the catalog database.
    """
    conn.executescript(CATALOG_SCHEMA_SQL)
    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(movies)").fetchall()
    }
    if "budget" not in existing_cols:
        conn.execute("ALTER TABLE movies ADD COLUMN budget INTEGER;")
    if "revenue" not in existing_cols:
        conn.execute("ALTER TABLE movies ADD COLUMN revenue INTEGER;")
    conn.commit()


def init_chat_schema(conn: sqlite3.Connection) -> None:
    """Create chat session persistence table and index if absent.

    Args:
        conn: Open SQLite connection to the chat sessions database.
    """
    conn.executescript(CHAT_SCHEMA_SQL)
    conn.commit()


class DatabaseManager:
    """Unified manager for catalog SQLite, chat SQLite, ChromaDB, and TTLCache.

    Responsibilities:
        - Manage connections to the isolated catalog and chat SQLite databases.
        - Provide lazy access to the embedded ChromaDB `movies_semantic` collection.
        - Persist and retrieve multi-turn conversation history per `session_id`.
        - Cache deterministic tool query outputs via an in-memory `TTLCache`.
    """

    COLLECTION_NAME = "movies_semantic"

    def __init__(
        self,
        settings: Settings | None = None,
        catalog_conn: sqlite3.Connection | None = None,
        chat_conn: sqlite3.Connection | None = None,
        chroma_collection: Any | None = None,
    ) -> None:
        """Initialize database paths, optional injected connections, and tool cache.

        Args:
            settings: Optional Settings instance; defaults to `get_settings()`.
            catalog_conn: Optional pre-opened catalog SQLite connection (used in tests).
            chat_conn: Optional pre-opened chat SQLite connection (used in tests).
            chroma_collection: Optional mocked or pre-built Chroma collection.
        """
        self.settings = settings or get_settings()
        self._injected_catalog_conn = catalog_conn
        self._injected_chat_conn = chat_conn
        self._chroma_client: chromadb.PersistentClient | None = None
        self._chroma_collection = chroma_collection
        self.tool_cache: TTLCache[str, Any] = TTLCache(
            maxsize=self.settings.TOOL_CACHE_MAXSIZE,
            ttl=self.settings.TOOL_CACHE_TTL_SECONDS,
        )

        # Step 1: Ensure chat database schema exists on startup
        if self._injected_chat_conn is not None:
            self._injected_chat_conn.row_factory = sqlite3.Row
            init_chat_schema(self._injected_chat_conn)
        else:
            Path(self.settings.CHAT_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
            with self._managed_sqlite(self.settings.CHAT_DB_PATH) as conn:
                init_chat_schema(conn)

        # Step 2: Ensure row_factory is configured on injected catalog connection
        if self._injected_catalog_conn is not None:
            self._injected_catalog_conn.row_factory = sqlite3.Row
            self._injected_catalog_conn.execute("PRAGMA foreign_keys = ON;")

    @staticmethod
    def _open_sqlite(db_path: str) -> sqlite3.Connection:
        """Open a SQLite connection with foreign keys and dict-like rows enabled.

        Args:
            db_path: Filesystem path to the SQLite database file.

        Returns:
            Configured `sqlite3.Connection`.
        """
        conn = sqlite3.connect(db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @staticmethod
    @contextmanager
    def _managed_sqlite(db_path: str) -> Iterator[sqlite3.Connection]:
        """Context manager that opens and explicitly closes a SQLite connection."""
        conn = DatabaseManager._open_sqlite(db_path)
        try:
            yield conn
        finally:
            conn.close()

    def execute_catalog_query(
        self, sql: str, params: tuple[Any, ...] | list[Any] = ()
    ) -> list[dict[str, Any]]:
        """Run a read-only parameterized SQL query against the catalog database.

        Args:
            sql: Parameterized SQL SELECT query using `?` placeholders.
            params: Bound parameter values matching `?` placeholders.

        Returns:
            List of result rows converted to plain dictionaries.
        """
        # Step 1: Use injected test connection if provided without closing it
        if self._injected_catalog_conn is not None:
            rows = self._injected_catalog_conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

        # Step 2: Open and close short-lived connection to file-backed catalog DB
        with self._managed_sqlite(self.settings.CATALOG_DB_PATH) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def get_chroma_collection(self) -> Any:
        """Return the ChromaDB `movies_semantic` collection, initializing lazily.

        Returns:
            ChromaDB Collection instance (or injected mock in tests).
        """
        if self._chroma_collection is not None:
            return self._chroma_collection

        # Step 1: Initialize PersistentClient using lightweight default ONNX embeddings
        Path(self.settings.CHROMA_PATH).mkdir(parents=True, exist_ok=True)
        self._chroma_client = chromadb.PersistentClient(path=self.settings.CHROMA_PATH)
        self._chroma_collection = self._chroma_client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        return self._chroma_collection

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tools_used: list[str] | None = None,
        skill_used: str | None = None,
    ) -> None:
        """Persist a single user or assistant turn into `data/chat/sessions.db`.

        Args:
            session_id: Unique conversation identifier.
            role: Speaker role (`"user"` or `"assistant"`).
            content: Message text.
            tools_used: Optional list of tool names executed during this turn.
            skill_used: Optional active skill name applied during this turn.
        """
        tools_json = json.dumps(tools_used) if tools_used else None
        sql = """
            INSERT INTO chat_messages (session_id, role, content, tools_used, skill_used)
            VALUES (?, ?, ?, ?, ?)
        """
        params = (session_id, role, content, tools_json, skill_used)

        if self._injected_chat_conn is not None:
            self._injected_chat_conn.execute(sql, params)
            self._injected_chat_conn.commit()
            return

        with self._managed_sqlite(self.settings.CHAT_DB_PATH) as conn:
            conn.execute(sql, params)
            conn.commit()

    def get_session_history(self, session_id: str) -> list[dict[str, Any]]:
        """Fetch ordered conversation history for a session.

        Args:
            session_id: Unique conversation identifier.

        Returns:
            Ordered list of message dicts with parsed `tools_used` lists.
        """
        sql = """
            SELECT id, session_id, role, content, tools_used, skill_used, created_at
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY id ASC
        """
        if self._injected_chat_conn is not None:
            rows = self._injected_chat_conn.execute(sql, (session_id,)).fetchall()
        else:
            with self._managed_sqlite(self.settings.CHAT_DB_PATH) as conn:
                rows = conn.execute(sql, (session_id,)).fetchall()

        # Step 1: Parse serialized JSON tool lists into native Python lists
        history: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            raw_tools = item.get("tools_used")
            item["tools_used"] = json.loads(raw_tools) if raw_tools else []
            history.append(item)
        return history

    def delete_session(self, session_id: str) -> int:
        """Delete all persisted chat messages for `session_id` and return deleted row count."""
        sql = "DELETE FROM chat_messages WHERE session_id = ?"
        if self._injected_chat_conn is not None:
            cursor = self._injected_chat_conn.execute(sql, (session_id,))
            self._injected_chat_conn.commit()
            return int(cursor.rowcount)
        with self._managed_sqlite(self.settings.CHAT_DB_PATH) as conn:
            cursor = conn.execute(sql, (session_id,))
            conn.commit()
            return int(cursor.rowcount)

    def get_catalog_movie_count(self) -> int:
        """Return total number of movies stored in the SQLite catalog.

        Returns:
            Integer count of rows in `movies`, or 0 if unavailable.
        """
        try:
            rows = self.execute_catalog_query("SELECT COUNT(*) AS cnt FROM movies")
            return int(rows[0]["cnt"]) if rows else 0
        except sqlite3.Error:
            return 0

    def get_chroma_vector_count(self) -> int:
        """Return total number of vectors indexed in ChromaDB.

        Returns:
            Integer count of vectors in `movies_semantic`, or 0 if unavailable.
        """
        try:
            collection = self.get_chroma_collection()
            return int(collection.count())
        except Exception:
            return 0
