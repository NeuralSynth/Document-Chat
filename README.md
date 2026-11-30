# Document Chat — a RAG pipeline with citations

Upload PDFs, text or Markdown and chat with them. Answers are streamed, grounded in the retrieved passages, and cite the source file and page. Retrieval is self-correcting (CRAG): irrelevant chunks are filtered out and weak queries are rewritten and retried.

<!-- TODO: add docs/screenshot.png (chat UI with citations) and uncomment:
![Chat with citations](docs/screenshot.png)
-->

## Stack

| Layer      | Technology                                                              |
|------------|-------------------------------------------------------------------------|
| Frontend   | React + Vite                                                            |
| Backend    | FastAPI (Python)                                                        |
| Embeddings | Configurable (`EMBEDDING_MODEL`, default Gemini `text-embedding-004`)   |
| Vector DB  | Qdrant Cloud                                                            |
| LLM        | Configurable (`LLM_MODEL`, default `gemini-2.5-flash`), streamed        |
| Infra      | Docker + Docker Compose                                                 |

LLM and embeddings go through the OpenAI-compatible SDK, so any provider that exposes that API works by setting `API_BASE_URL`, `LLM_MODEL` and `EMBEDDING_MODEL` (Gemini, OpenAI, or a local Ollama — see `backend/.env.example`). If you change the embedding model, set `VECTOR_DIM` to match and re-ingest.

## RAG Pipeline

```
PDF/TXT/MD upload
    → parse (PyMuPDF / UTF-8 decode)
    → chunk  (fixed-size 2000 chars, 200 char overlap, sentence-boundary snapping)
    → embed  (configured embedding model, batched)
    → store  (Qdrant, cosine similarity, doc_id metadata)

User query
    → embed query (same model)
    → retrieve top-6 chunks (cosine search, optionally filtered by doc_id)
    → grade each chunk for relevance (CRAG); if none pass, rewrite the query and retry once
    → build context (source + page citations)
    → generate (strict grounding prompt, streamed SSE)
```

CRAG can be turned off with `ENABLE_CRAG=false`; `MAX_REWRITE_ATTEMPTS` controls retries.

## Evaluation

`backend/eval/` contains a small harness that measures **retrieval hit-rate** and **latency** against a fixed Q&A set (12 answerable questions + 1 unanswerable) over a synthetic document, so the model can't answer from prior knowledge.

```bash
cd backend
python -m eval.run_eval                 # retrieval + generation
python -m eval.run_eval --no-generate   # retrieval only (no LLM calls)
```

- **hit@k / MRR** — a hit means one of the top-k retrieved chunks contains the gold evidence string.
- **Answer check** — the generated answer contains the key fact; the unanswerable question must be declined.
- **Latency** — p50/p95 for query embedding, vector search, time-to-first-token and end-to-end (includes CRAG grading calls).

The eval uses 500-char chunks by default (so top-6 isn't simply "the whole document"); pass `--corpus` / `--qa` to evaluate your own documents. Results are written to `backend/eval/results.json`.

<!-- TODO: paste results table from `python -m eval.run_eval` here (model, chunk size, hit@1/3/6, MRR, p50/p95 latency). -->

### Chunking Strategy

See `backend/app/services/chunker.py` for full documentation.

- **Fixed-size with overlap**: 2000 character chunks, 200 character overlap so context is never lost at boundaries.
- **Sentence-boundary snapping**: After computing the raw cut point, the chunker walks back up to 100 characters to find the nearest sentence end (`.`, `!`, `?`) so chunks never cut mid-sentence.
- **Per-page chunking**: For PDFs, each page is chunked independently so page number metadata is preserved in every chunk and surfaced in citations.

## Architecture & Design Patterns

| Pattern                  | Implementation                              | Purpose                                               |
|--------------------------|---------------------------------------------|-------------------------------------------------------|
| **Settings Pattern**     | `app/config.py`                             | Centralized, validated config via `pydantic-settings` |
| **Repository Pattern**   | `app/repositories/vector_store.py`          | Abstracts Qdrant operations behind a clean interface  |
| **Service Layer**        | `app/services/ingest.py`, `query.py`        | Business logic separated from HTTP handlers           |
| **Dependency Injection** | `app/dependencies.py` + FastAPI `Depends()` | Loose coupling, testability                           |
| **Singleton (Lifespan)** | `app/clients.py` + app lifespan             | Clients created once, shared across requests          |
| **App Factory**          | `app/main.py` → `create_app()`              | Configurable app creation                             |

## Recent Enhancements

### Robust Deletion Workflow
To ensure a stable and transparent document management experience, the deletion process has been hardened:
- **Qdrant Payload Indexing**: Automatically ensures a `doc_id` keyword index exists in Qdrant, preventing "Index required" errors during filtered deletions.
- **Enhanced UI Feedback**: The `DocumentList` component now features real-time deletion feedback with loading spinners and error state indicators.
- **Detailed Error Propagation**: Backend errors are now parsed and surfaced to the UI, providing actionable feedback (e.g., when a vector store operation fails).
- **Backend Traceability**: Instrumented deletion routes with structured logging to track request lifecycle and catch synchronization mismatches.

## Local Setup

### Prerequisites
- Docker & Docker Compose
- An API key for an OpenAI-compatible provider (default: Gemini, [aistudio.google.com](https://aistudio.google.com))
- Qdrant Cloud account ([cloud.qdrant.io](https://cloud.qdrant.io)) — free tier is sufficient

### Run (Docker — Production)

```bash
git clone <repo-url>
cd notebooklm-clone

cp .env.example .env
# Fill in your API keys in .env

docker compose up --build
```

Open [http://localhost:3000](http://localhost:3000).

### Run (Docker — Development with live reload)

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

### Without Docker (dev mode)

**Backend:**
```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill keys
uvicorn app.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev   # runs on :3000, proxies /api to :8000
```

## Deployment

- **Backend** → Render (point at `backend/Dockerfile`, set env vars in Render dashboard)
- **Frontend** → Vercel (set `VITE_API_URL=https://your-render-backend.onrender.com` in Vercel env vars)

### Production Checklist
- [ ] Set `ALLOWED_ORIGINS` to your Vercel URL in backend env vars
- [ ] Set `VITE_API_URL` to your Render backend URL in Vercel env vars
- [ ] Verify `API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY` are set
- [ ] Test `docker compose up --build` end-to-end before deploying

## Project Structure

```
notebooklm-clone/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py               # App factory, lifespan, middleware
│   │   ├── config.py             # Settings (pydantic-settings)
│   │   ├── clients.py            # Singleton client manager
│   │   ├── dependencies.py       # FastAPI DI wiring
│   │   ├── exceptions.py         # Custom exceptions + handlers
│   │   ├── routes/
│   │   │   ├── health.py         # GET /api/health
│   │   │   ├── documents.py      # Upload, list, delete
│   │   │   └── chat.py           # SSE streaming chat
│   │   ├── services/
│   │   │   ├── ingest.py         # Parse → chunk → embed → store
│   │   │   ├── query.py          # Embed → retrieve → generate
│   │   │   └── chunker.py        # Chunking strategy
│   │   ├── repositories/
│   │   │   └── vector_store.py   # Qdrant abstraction
│   │   └── schemas/
│   │       └── models.py         # Pydantic request/response models
│   ├── eval/                     # Retrieval hit-rate + latency harness
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── api.js
│   │   └── components/
│   │       ├── Upload.jsx
│   │       ├── DocumentList.jsx
│   │       └── Chat.jsx
│   ├── Dockerfile
│   └── package.json
├── docker-compose.yml          # Production
├── docker-compose.dev.yml      # Development override
└── .env.example
```
