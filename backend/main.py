"""
backend/main.py
───────────────
FastAPI application – exposes three endpoints:

  POST /ingest     → parse, chunk, embed and store the PDF
  POST /ask        → RAG query with SQL logging
  GET  /analytics  → aggregated SQL analytics

Design notes
────────────
• The RAGPipeline singleton is imported from rag_pipeline.py.
  FastAPI's lifespan event initialises the SQLite schema on startup.
• All error cases return structured JSON (never raw stack traces).
• CORS is open so the Streamlit frontend can call from a different port.
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from backend import database as db
from backend.rag_pipeline import pipeline
from backend.schemas import (
    AnalyticsResponse,
    AnswerRate,
    AskRequest,
    AskResponse,
    FrequentQuery,
    IngestResponse,
    UnansweredQuery,
    VolumePoint,
)


# ── Lifespan: runs once on startup ────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the database schema before accepting requests."""
    db.init_db()
    yield
    # (nothing to tear down)


# ── Application factory ───────────────────────────────────────────────────────

app = FastAPI(
    title="AWS Customer Agreement RAG API",
    description=(
        "A Retrieval-Augmented Generation system that answers questions about "
        "the AWS Customer Agreement, backed by ChromaDB + HuggingFace + SQLite."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow Streamlit (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest the AWS Customer Agreement PDF into ChromaDB",
    tags=["RAG"],
)
def ingest_document() -> IngestResponse:
    """
    Parse the configured PDF, split it into chunks using CharacterTextSplitter
    (chunk_size=1000, overlap=200), embed with OpenAI text-embedding-3-small,
    and store in ChromaDB.

    Call this once before querying.  Re-calling is safe – documents are appended.
    """
    try:
        chunks_stored = pipeline.ingest_pdf()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PDF not found: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        ) from exc

    return IngestResponse(
        message=f"Successfully ingested PDF. {chunks_stored} chunks stored.",
        chunks_stored=chunks_stored,
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question about the AWS Customer Agreement",
    tags=["RAG"],
)
def ask_question(body: AskRequest) -> AskResponse:
    """
    Run the RAG pipeline:
      1. Embed the query with text-embedding-3-small
      2. Retrieve top-k relevant chunks from ChromaDB
      3. Construct a prompt and call gpt-4o-mini
      4. Log the interaction to SQLite
      5. Return the answer + source chunks + latency

    Returns a structured response even when the answer is not in the document.
    """
    query = body.query.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query must not be empty.",
        )

    t_start = time.perf_counter()

    try:
        result = pipeline.ask(query)
    except RuntimeError as exc:
        # No documents ingested yet
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG pipeline error: {exc}",
        ) from exc

    latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

    # Persist to SQLite for analytics
    db.log_query(
        query=query,
        answer=result["answer"],
        source_chunks=result["sources"],
        answered=result["answered"],
        latency_ms=latency_ms,
    )

    return AskResponse(
        query=query,
        answer=result["answer"],
        sources=result["sources"],
        answered=result["answered"],
        latency_ms=latency_ms,
    )


@app.get(
    "/analytics",
    response_model=AnalyticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve usage analytics from the query log",
    tags=["Analytics"],
)
def get_analytics() -> AnalyticsResponse:
    """
    Run SQL analytics queries against the query_logs table and return:
      • Average response latency
      • Most frequently asked questions (top 10)
      • Queries where no answer was found in context
      • Daily query volume (for a time-series chart)
      • Overall answer rate
    """
    try:
        avg_latency = db.get_average_latency()
        frequent = db.get_most_frequent_queries(limit=10)
        unanswered = db.get_unanswered_queries(limit=20)
        volume = db.get_query_volume_over_time()
        rate = db.get_answer_rate()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Analytics query failed: {exc}",
        ) from exc

    return AnalyticsResponse(
        avg_latency_ms=avg_latency,
        most_frequent_queries=[FrequentQuery(**row) for row in frequent],
        unanswered_queries=[UnansweredQuery(**row) for row in unanswered],
        query_volume_over_time=[VolumePoint(**row) for row in volume],
        answer_rate=AnswerRate(**rate),
    )


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check() -> dict:
    """Simple liveness probe."""
    return {"status": "ok"}
