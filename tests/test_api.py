"""Integration tests for FastAPI REST endpoints and observability routes."""

from __future__ import annotations


def test_health_and_metrics_endpoints(client) -> None:
    """Verify /, /health, and /metrics return landing links, catalog status, and telemetry."""
    home = client.get("/")
    assert home.status_code == 200
    assert "Conversational Movie AI REST API" in home.text
    assert "/docs" in home.text

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["sqlite_movies"] == 6
    assert body["chroma_vectors"] == 6
    assert body["active_provider"] == "ollama"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    metrics_body = metrics_resp.json()
    assert metrics_body["http"]["request_count"] >= 1
    assert "p50_latency_ms" in metrics_body["http"]
    assert "llm_calls" in metrics_body["ai"]


def test_movies_search_and_detail_endpoints(client) -> None:
    """Verify /api/v1/movies and /api/v1/movies/{id} contracts and 404/422 handling."""
    resp = client.get("/api/v1/movies", params={"genre": "Crime", "min_rating": 8.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    titles = {m["title"] for m in data["movies"]}
    assert titles == {"The Dark Knight", "Pulp Fiction"}

    detail = client.get("/api/v1/movies/27205")
    assert detail.status_code == 200
    assert detail.json()["title"] == "Inception"

    missing = client.get("/api/v1/movies/9999999")
    assert missing.status_code == 404

    bad_genre = client.get("/api/v1/movies", params={"genre": "NotAGenre"})
    assert bad_genre.status_code == 422

    exact_rating = client.get("/api/v1/movies", params={"director": "Christopher Nolan", "rating": 8.1})
    assert exact_rating.status_code == 200
    assert {m["title"] for m in exact_rating.json()["movies"]} == {"Inception", "Interstellar"}


def test_chat_history_and_observability_metrics(client) -> None:
    """Verify POST /api/v1/chat, X-Trace-ID header, session history, and AI metrics."""
    chat_resp = client.post(
        "/api/v1/chat",
        json={"message": "Movies about dreams and subconscious heists"},
    )
    assert chat_resp.status_code == 200
    assert "X-Trace-ID" in chat_resp.headers
    payload = chat_resp.json()
    assert set(payload.keys()) == {"session_id", "reply", "trace_id"}
    assert payload["reply"]
    session_id = payload["session_id"]

    history_resp = client.get(f"/api/v1/chat/{session_id}/history")
    assert history_resp.status_code == 200
    history_body = history_resp.json()
    assert history_body["session_id"] == session_id
    assert len(history_body["messages"]) == 2

    missing_hist = client.get("/api/v1/chat/nonexistent-session/history")
    assert missing_hist.status_code == 404

    metrics_body = client.get("/metrics").json()
    assert metrics_body["ai"]["tool_calls"]["semantic_search"] == 1
    assert metrics_body["ai"]["llm_calls"] == 2


def test_delete_chat_session(client) -> None:
    """Verify DELETE /api/v1/chat/sessions/{session_id} clears history and memory."""
    chat_resp = client.post("/api/v1/chat", json={"message": "Hi"})
    assert chat_resp.status_code == 200
    session_id = chat_resp.json()["session_id"]

    del_resp = client.delete(f"/api/v1/chat/sessions/{session_id}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"status": "deleted", "session_id": session_id}

    hist_resp = client.get(f"/api/v1/chat/{session_id}/history")
    assert hist_resp.status_code == 404

    missing_del = client.delete("/api/v1/chat/sessions/nonexistent-session")
    assert missing_del.status_code == 404
