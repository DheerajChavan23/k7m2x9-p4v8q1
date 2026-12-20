"""Idempotent ETL pipeline for TMDB 5000 CSVs -> SQLite catalog + ChromaDB.

Reads `data/raw/tmdb_5000_movies.csv` and `data/raw/tmdb_5000_credits.csv`,
normalizes movies, genres, ratings, directors, and top cast into
`data/catalog/movies.db`, and upserts clean plot+keyword embeddings into
`data/catalog/chroma/`.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd

# Ensure project root is on sys.path when executed as `python scripts/ingest.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.services.database import init_catalog_schema

BATCH_SIZE = 200
COLLECTION_NAME = "movies_semantic"


def parse_json_list(raw_value: Any) -> list[dict[str, Any]]:
    """Safely parse a JSON array string from a TMDB CSV column.

    Args:
        raw_value: Raw cell value (JSON string or NaN).

    Returns:
        Parsed list of dictionaries, or an empty list if missing/invalid.
    """
    if pd.isna(raw_value) or not isinstance(raw_value, str) or not raw_value.strip():
        return []
    try:
        parsed = json.loads(raw_value)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def extract_director(crew_raw: Any) -> str | None:
    """Return the first crew member whose job is `'Director'`.

    Args:
        crew_raw: Raw JSON string from the `crew` column.

    Returns:
        Director's name, or None if unavailable.
    """
    for member in parse_json_list(crew_raw):
        if member.get("job") == "Director" and member.get("name"):
            return str(member["name"]).strip()
    return None


def extract_top_cast(cast_raw: Any, limit: int = 5) -> str:
    """Return the top `limit` billed actor names joined by `', '`.

    Args:
        cast_raw: Raw JSON string from the `cast` column.
        limit: Maximum number of top-billed actors to include.

    Returns:
        Comma-separated actor names, or empty string if unavailable.
    """
    cast_list = parse_json_list(cast_raw)
    names = [str(actor["name"]).strip() for actor in cast_list[:limit] if actor.get("name")]
    return ", ".join(names)


def extract_names(json_raw: Any) -> list[str]:
    """Extract `name` strings from TMDB `genres` or `keywords` JSON arrays.

    Args:
        json_raw: Raw JSON string containing objects with a `name` key.

    Returns:
        List of extracted non-empty names.
    """
    return [str(item["name"]).strip() for item in parse_json_list(json_raw) if item.get("name")]


def load_and_merge_csvs(movies_csv: Path, credits_csv: Path) -> pd.DataFrame:
    """Load TMDB movies and credits CSVs and perform a 1:1 join on movie ID.

    Args:
        movies_csv: Path to `tmdb_5000_movies.csv`.
        credits_csv: Path to `tmdb_5000_credits.csv`.

    Returns:
        Merged DataFrame with parsed `release_year` (DD-MM-YYYY format).
    """
    # Step 1: Read raw CSV files
    movies_df = pd.read_csv(movies_csv)
    credits_df = pd.read_csv(credits_csv)

    # Step 2: Join on movies.id == credits.movie_id
    merged = movies_df.merge(
        credits_df[["movie_id", "cast", "crew"]],
        left_on="id",
        right_on="movie_id",
        how="inner",
    )

    # Step 3: Parse DD-MM-YYYY release_date strictly with dayfirst=True
    merged["release_year"] = pd.to_datetime(
        merged["release_date"], dayfirst=True, errors="coerce"
    ).dt.year

    return merged


def populate_sqlite(df: pd.DataFrame, catalog_db_path: Path) -> int:
    """Rebuild normalized SQLite catalog tables idempotently from merged records.

    Args:
        df: Merged TMDB DataFrame.
        catalog_db_path: Target SQLite database path.

    Returns:
        Total number of movie rows inserted.
    """
    catalog_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(catalog_db_path))
    conn.execute("PRAGMA foreign_keys = ON;")

    try:
        # Step 1: Ensure schema exists and clear previous rows idempotently
        init_catalog_schema(conn)
        conn.execute("DELETE FROM movie_genres;")
        conn.execute("DELETE FROM ratings;")
        conn.execute("DELETE FROM movies;")
        conn.execute("DELETE FROM genres;")

        # Step 2: Collect unique genres and assign deterministic sorted IDs
        all_genres: set[str] = set()
        row_genres: list[list[str]] = []
        for raw_g in df["genres"]:
            names = extract_names(raw_g)
            row_genres.append(names)
            all_genres.update(names)

        genre_id_map: dict[str, int] = {}
        for idx, genre_name in enumerate(sorted(all_genres), start=1):
            conn.execute("INSERT INTO genres (id, name) VALUES (?, ?)", (idx, genre_name))
            genre_id_map[genre_name] = idx

        # Step 3: Insert movies, ratings, and movie_genres mappings
        movie_rows: list[tuple[Any, ...]] = []
        rating_rows: list[tuple[Any, ...]] = []
        movie_genre_rows: list[tuple[int, int]] = []

        for row, genres_list in zip(df.itertuples(index=False), row_genres):
            movie_id = int(row.id)
            release_year = None if pd.isna(row.release_year) else int(row.release_year)
            overview = "" if pd.isna(row.overview) else str(row.overview).strip()
            director = extract_director(row.crew)
            cast_members = extract_top_cast(row.cast, limit=5)
            popularity = 0.0 if pd.isna(row.popularity) else float(row.popularity)
            budget = 0 if pd.isna(row.budget) else int(row.budget)
            revenue = 0 if pd.isna(row.revenue) else int(row.revenue)
            vote_average = 0.0 if pd.isna(row.vote_average) else float(row.vote_average)
            vote_count = 0 if pd.isna(row.vote_count) else int(row.vote_count)

            movie_rows.append(
                (
                    movie_id,
                    str(row.title).strip(),
                    release_year,
                    overview,
                    director,
                    cast_members,
                    popularity,
                    budget,
                    revenue,
                )
            )
            rating_rows.append((movie_id, vote_average, vote_count))
            for g_name in set(genres_list):
                movie_genre_rows.append((movie_id, genre_id_map[g_name]))

        conn.executemany(
            """
            INSERT INTO movies (
                id, title, release_year, overview, director, cast_members, popularity, budget, revenue
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            movie_rows,
        )
        conn.executemany(
            "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (?, ?, ?)",
            rating_rows,
        )
        conn.executemany(
            "INSERT INTO movie_genres (movie_id, genre_id) VALUES (?, ?)",
            movie_genre_rows,
        )
        conn.commit()
        return len(movie_rows)
    finally:
        conn.close()


def populate_chroma(df: pd.DataFrame, chroma_path: Path) -> int:
    """Upsert signal-only plot and keyword embeddings into ChromaDB in batches.

    Args:
        df: Merged TMDB DataFrame.
        chroma_path: Directory path for ChromaDB persistence.

    Returns:
        Total number of vectors present in the collection after ingestion.
    """
    chroma_path.parent.mkdir(parents=True, exist_ok=True)
    chroma_path.mkdir(parents=True, exist_ok=True)

    # Step 1: Connect to PersistentClient using default lightweight ONNX model
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    # Step 2: Build noise-free documents (ONLY overview + keywords) and metadata
    for row in df.itertuples(index=False):
        movie_id = int(row.id)
        release_year = 0 if pd.isna(row.release_year) else int(row.release_year)
        overview = "" if pd.isna(row.overview) else str(row.overview).strip()
        keywords = extract_names(row.keywords)
        vote_average = 0.0 if pd.isna(row.vote_average) else float(row.vote_average)

        document = f"Plot: {overview}\nThemes & Keywords: {', '.join(keywords)}"
        ids.append(str(movie_id))
        documents.append(document)
        metadatas.append(
            {
                "movie_id": movie_id,
                "release_year": release_year,
                "vote_average": vote_average,
            }
        )

    # Step 3: Upsert in batches of 200 for idempotent indexing
    total = len(ids)
    for start in range(0, total, BATCH_SIZE):
        end = start + BATCH_SIZE
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"Upserted ChromaDB batch {min(end, total)}/{total}")

    return int(collection.count())


def run_ingestion() -> None:
    """Execute full ETL pipeline from raw CSVs into SQLite and ChromaDB."""
    settings = get_settings()
    movies_csv = PROJECT_ROOT / "data" / "raw" / "tmdb_5000_movies.csv"
    credits_csv = PROJECT_ROOT / "data" / "raw" / "tmdb_5000_credits.csv"

    print(f"Loading CSVs from {movies_csv.parent}...")
    df = load_and_merge_csvs(movies_csv, credits_csv)
    print(f"Merged {len(df)} records.")

    catalog_path = PROJECT_ROOT / settings.CATALOG_DB_PATH
    sqlite_count = populate_sqlite(df, catalog_path)
    print(f"SQLite ingestion complete: {sqlite_count} movies in {catalog_path}")

    chroma_path = PROJECT_ROOT / settings.CHROMA_PATH
    chroma_count = populate_chroma(df, chroma_path)
    print(f"ChromaDB ingestion complete: {chroma_count} vectors in {chroma_path}")


if __name__ == "__main__":
    run_ingestion()
