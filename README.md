# Conversational Movie AI REST API

A Proof of Concept (POC) REST API for a conversational movie assistant powered by the **TMDB 5000 Movie Dataset** (`4,803` films spanning `1916–2017`). It combines deterministic SQLite retrieval, semantic plot search in ChromaDB, Python-computed financial analytics, and local open-source LLM generation via Ollama.

---

## 1. Project Overview

The goal of this application is to answer both **structured metadata queries** (*"What is the name of the movie directed by Guy Ritchie with 7.5 rating?"*, *"Top rated sci-fi thrillers"*) and **abstract plot/theme queries** (*"Movies about a lonely robot left behind on a ruined Earth"*) in natural language—without letting the LLM write raw SQL or hallucinate facts outside the catalog.

Every conversational turn flows through a **LangGraph** ReAct agent backed by **Pydantic-validated tools** and deterministic guardrails, while direct REST endpoints expose structured catalog search, health checks, and telemetry.

---

## 2. Key Features

- **Hybrid Retrieval (`SQLite` + `ChromaDB`):** Parameterized `?` SQL queries (`structured_search`) for exact metadata filtering paired with signal-only plot embeddings (`semantic_search`) hydrated from SQLite.
- **Zero Raw Text-to-SQL:** The LLM never writes SQL; it invokes strictly typed Pydantic tool schemas with allowlisted sorting (`rating`, `popularity`, `year`, `title`) and range validation.
- **Deterministic Box Office ROI Analytics (`box_office_stats`):** Excludes unknown (`0`/missing) budget or revenue films, computes median and mean ROI in Python (`SQLite` lacks `MEDIAN()`), enforces `min_films >= 3`, and reports exclusion counts.
- **Progressive Skill Routing (`SkillLoader`):** Dynamically injects specialized Markdown playbooks (`skills/complex_recommendation.md`, `skills/box_office_roi.md`) only when comparative, hybrid, or ROI triggers appear.
- **Multi-Turn Memory & Grounding Guardrail:** Persists thread checkpoints via LangGraph `SqliteSaver` (`data/chat/sessions.db`) and enforces a deterministic fallback when retrieval tools return zero matches.
- **Observability & Evaluation Suite:** `X-Trace-ID` correlation, structured JSON logs, rolling `GET /metrics` telemetry, optional Langfuse callback tracing, and a 24-case Golden Dataset evaluation runner.

---

## 3. Architecture

### High-Level System Design

```mermaid
flowchart LR
    Client["Client / Swagger UI"] --> API["FastAPI REST Layer"]
    API -->|"Chat"| Agent["MovieAgent (LangGraph + Skills)"]
    API -->|"Direct Filter"| Tools["Retrieval & ROI Tools"]
    Agent <-->|"Reasoning"| LLM["Ollama (llama3.2)"]
    Agent -->|"Tool Calls"| Tools
    Tools --> Data[("SQLite + ChromaDB")]
    Agent <-->|"Memory"| ChatDB[("Session DB")]
    Agent -.->|"Traces"| Obs["Metrics & Langfuse"]
```

### Complex / Multi-Tool Sequence Flow

Example execution for *"Compare Christopher Nolan and Quentin Tarantino's top crime films."* (or hybrid multi-step retrieval):

```mermaid
sequenceDiagram
    participant U as User
    participant F as FastAPI (/api/v1/chat)
    participant A as MovieAgent (LangGraph)
    participant M as ChatOllama (llama3.2)
    participant T as Tools (SQLite / ChromaDB)
    participant D as Guardrail & Persistence

    U->>F: POST /api/v1/chat (message, session_id?)
    F->>A: agent.run(message, session_id, trace_id)
    A->>A: SkillLoader.match_skill() -> complex_recommendation
    A->>M: Prompt + Skill Playbook + Tool Schemas
    M-->>A: AIMessage with parallel tool_calls (Nolan, Tarantino)
    A->>T: Execute structured_search x2 via ToolNode
    T-->>A: ToolMessages (JSON rows from movies.db)
    A->>M: MessagesState (Human + AI + ToolMessages)
    M-->>A: Final grounded comparison response
    A->>D: Check empty-results guardrail & save to sessions.db
    D-->>F: AgentResult (reply, sources, tools_used, trace_id)
    F-->>U: 200 OK + X-Trace-ID header
```

---

## 4. Technology Stack

| Component | Technology | Role in Application |
| :--- | :--- | :--- |
| **Web Framework** | `FastAPI`, `Uvicorn` | REST endpoints, OpenAPI/Swagger UI (`/docs`), lifespan & `X-Trace-ID` middleware |
| **Validation & Config** | `Pydantic v2`, `pydantic-settings` | Request/response DTOs, `.env` configuration, strict tool argument validation |
| **Agent Orchestration** | `LangGraph`, `langgraph-checkpoint-sqlite` | Cyclic `model <-> tools` ReAct graph, parallel `ToolNode`, persistent `SqliteSaver` memory |
| **LLM Integration** | `LangChain`, `langchain-ollama` (`Ollama`) | Local open-source `llama3.2` inference (`temperature=0.0`) via `ChatOllama` |
| **Relational Store** | `SQLite` (`sqlite3`) | Normalized catalog (`movies`, `genres`, `movie_genres`, `ratings`) + isolated `sessions.db` |
| **Vector Store** | `ChromaDB` | Embedded persistent HNSW index over plot + keyword ONNX embeddings (`all-MiniLM-L6-v2`) |
| **ETL & Caching** | `pandas`, `cachetools`, `PyYAML` | CSV ingestion (`DD-MM-YYYY`), bounded `TTLCache` for tool queries, YAML skill parsing |
| **Observability & Testing** | `Langfuse`, `pytest`, `httpx` | Optional trace tree export, offline unit/API tests (`TestClient`), and eval harness |

---

## 5. Installation and Setup

### Prerequisites
- **Python 3.11–3.13** (3.14 works with `tokenizers<1.0.0`, pinned in `requirements.txt`)
- **Ollama** installed locally ([ollama.com/download](https://ollama.com/download))

### Step 1: Clone & create a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install Python dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Pull the local Ollama model & configure `.env`
```bash
ollama pull llama3.2
cp .env.example .env
```
*(Optional: Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` to enable Langfuse tracing; leave blank for local JSON logs and `/metrics` only.)*

### Step 4: Prepare dataset & run ETL ingestion
Ensure `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` (from the Kaggle TMDB 5000 Movie Dataset) are in `data/raw/`, then run:
```bash
python scripts/ingest.py
```

### Step 5: Start the FastAPI server
```bash
uvicorn src.main:app --reload
```
- **Landing Page:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

---

## 6. Dataset and Data Ingestion

[scripts/ingest.py](scripts/ingest.py) performs an **idempotent** ETL pipeline from `data/raw/tmdb_5000_movies.csv` and `data/raw/tmdb_5000_credits.csv` into two isolated local stores:

1. **Normalized SQLite Catalog (`data/catalog/movies.db`):**
   - `movies`: `id`, `title`, `release_year` (parsed strictly with `dayfirst=True`), `overview`, `director`, `cast_members` (top 5 billed), `popularity`, `budget`, `revenue`.
   - `genres` & `movie_genres`: Normalized many-to-many join tables across the 20 TMDB genres.
   - `ratings`: `movie_id`, `vote_average`, `vote_count` with `COLLATE NOCASE` indexes.
2. **Signal-Only Vector Index (`data/catalog/chroma/`):**
   - Embeds **only** `Plot: {overview}\nThemes & Keywords: {keywords}` using ChromaDB's default lightweight ONNX model (`all-MiniLM-L6-v2`), storing `{movie_id, release_year, vote_average}` metadata for filtered similarity search without diluting plot embeddings with cast/director strings.

---

## 7. API Documentation

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | HTML landing page with quick links to `/docs`, `/redoc`, `/health`, `/metrics` |
| `/api/v1/chat` | `POST` | Conversational query (`{session_id?, message}`) returning `{session_id, reply, trace_id}` |
| `/api/v1/chat/{session_id}/history` | `GET` | Retrieve persisted conversation turns (`404` if missing) |
| `/api/v1/chat/sessions/{session_id}` | `DELETE` | Delete persisted history and session checkpoint memory (`404` if missing) |
| `/api/v1/movies` | `GET` | Direct SQL filter search (`genre`, `year`, `director`, `actor`, `rating`, `min_rating`, `max_rating`, `order_by`, `order_dir`, `limit`) |
| `/api/v1/movies/{movie_id}` | `GET` | Full normalized movie record (`404` if missing) |
| `/health` | `GET` | SQLite movie count, Chroma vector count, and active provider status |
| `/metrics` | `GET` | Rolling HTTP latency (`p50`/`p95`), error rates, token totals, tool & skill counters |

### Sample Requests & Responses

**1. Conversational Query (`POST /api/v1/chat`):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the top rated Christopher Nolan movies?"}'
```
```json
{
  "session_id": "39a904c8-e433-4aaf-bcc6-27530cacc8ae",
  "reply": "Here are the top-rated Christopher Nolan movies:\n1. **The Dark Knight (2008)** - 8.2/10\n2. **Inception (2010)** - 8.1/10\n3. **Interstellar (2014)** - 8.1/10",
  "trace_id": "c240f659-cdc6-4a12-b9f7-0b71e2dcc290"
}
```

**2. Multi-Turn Follow-up (`POST /api/v1/chat`):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "39a904c8-e433-4aaf-bcc6-27530cacc8ae", "message": "Tell me more about the second one."}'
```

**3. Direct Structured Filter (`GET /api/v1/movies`):**
```bash
curl "http://127.0.0.1:8000/api/v1/movies?director=Guy%20Ritchie&rating=7.5"
```
```json
{
  "count": 1,
  "movies": [
    {
      "movie_id": 107,
      "title": "Lock, Stock and Two Smoking Barrels",
      "release_year": 1998,
      "director": "Guy Ritchie",
      "vote_average": 7.5,
      "vote_count": 1648,
      "genres": "Comedy, Crime"
    }
  ]
}
```

**4. Box Office ROI Skill Query (`POST /api/v1/chat`):**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Which directors got the best return on budget in the 2000s?"}'
```

---

## 8. Retrieval and LLM Strategy

Instead of brittle text-to-SQL generation, responsibilities are cleanly split between **deterministic Python/SQL tools** and **LLM synthesis**:

1. **Tool Selection (`structured_search` vs. `semantic_search` vs. `box_office_stats`):**
   - Exact metadata lookups (`genre`, `director`, `cast`, `year`, `rating`/`min_rating`/`max_rating`, normalized `title`) route to `structured_search`, preventing SQL injection and enforcing `year_min <= year_max` / `min_rating <= max_rating` via Pydantic.
   - Abstract plot/vibe queries route to `semantic_search`, which queries ChromaDB and hydrates authoritative rows from SQLite in semantic rank order (`similarity = 1 / (1 + distance)`).
   - Financial/profitability queries route to `box_office_stats`, computing ROI ratios, medians, means, and zero-exclusion counts in Python so the LLM never invents math.
2. **Progressive Skill Injection:** `SkillLoader` inspects triggers in `skills/*.md` (`complex_recommendation.md`, `box_office_roi.md`) and injects domain-specific workflows only when relevant.
3. **Deterministic Grounding Guardrail:** `MovieAgent` inspects tool outputs after `graph.invoke()`; if tools were called and returned zero records, it returns a safe out-of-catalog response (`1916–2017`) instead of letting a small local LLM hallucinate.

---

## 9. Testing, Evaluation, and Observability

### Offline Unit & Integration Tests (`< 3s`, zero external dependencies)
```bash
pytest -v
```
Tests run against in-memory SQLite, `MockChromaCollection`, and `ScriptedChatModel` (`tests/conftest.py`), covering ETL parsing, Pydantic validation, SQL/vector tools, ROI math, skill routing, FastAPI routes, and evaluator checks (**23 passing tests**).

### Golden Dataset Evaluation (`24 cases`)
```bash
python evals/run_evals.py --verbose
```
Evaluates live `ChatOllama` performance across simple, medium, and hard cases (`structured_sql`, `semantic_search`, `complex_skill`, `multi_turn`, `negative`, `edge`, `box_office_roi`) measuring **Tool Selection**, **Skill Invocation**, **Citation Grounding** (titles, years, ratings, JSON-leak checks), **Answer Accuracy**, **Tool Efficiency**, and **Per-Turn Latency (`p50`/`p95` + LLM/Tool split)**.

![Golden Dataset Evaluation Summary](docs/images/eval_summary.jpg)

### Single-Turn Trace Debugging & Langfuse Observability
```bash
python scripts/debug_trace.py "Which directors got the best return on budget in the 2000s?" --session-id roi-debug
```
When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured in `.env`, every request exports nested LangGraph execution graphs, tool inputs/outputs, token counts, and skill tags to Langfuse:

![Langfuse Agent Execution Graph](docs/images/langfuse_graph.png)

---

## 10. Design Decisions, Limitations, and Future Improvements

- **Local 3B Model (`llama3.2`) vs. Latency & Tool Accuracy:** Running `llama3.2` locally keeps the POC 100% free and private, with `temperature=0.0` reducing variance. However, evaluation showed `99%+` of turn latency (`~50–60s`) comes from local CPU/VRAM token generation (vs. `<0.25s` for SQLite/Chroma), and 3B models occasionally struggle with multi-constraint tool arguments (`year_min` vs. `year_max`) or skipping tools on small talk. Switching `OLLAMA_MODEL` in `.env` to a 7B/8B model (`qwen2.5:7b` or `llama3.1:8b`) or a hosted API substantially improves accuracy and speed.
- **Static Catalog Cutoff (`1916–2017`):** TMDB 5000 does not include post-2017 releases; out-of-catalog queries are handled explicitly via prompt rules and the empty-results guardrail.
- **Non-Streaming REST Endpoint:** `POST /api/v1/chat` returns a complete JSON response. Adding Server-Sent Events (SSE) streaming would improve perceived latency and enable Time-To-First-Token (TTFT) tracking.
- **Single-Process In-Memory State:** `TTLCache` and `MetricsRegistry` are process-local (`threading.Lock`). Scaling horizontally across multiple workers would require Redis for caching and Prometheus/OpenTelemetry collectors for metrics.
