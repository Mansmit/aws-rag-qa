"""
backend/schemas.py
──────────────────
Pydantic models for all FastAPI request and response payloads.

Keeping schemas in a dedicated module (rather than inline in main.py) follows
the Single Responsibility Principle and makes them reusable / testable.
"""

from pydantic import BaseModel, Field


# ── /ingest ───────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    """Returned by POST /ingest on success."""

    message: str = Field(..., description="Human-readable status message.")
    chunks_stored: int = Field(
        ..., description="Number of text chunks embedded and stored in ChromaDB."
    )


# ── /ask ──────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    """Body expected by POST /ask."""

    query: str = Field(
        ...,
        min_length=1,
        description="The question to ask about the AWS Customer Agreement.",
        examples=["What is the AWS Customer Agreement?"],
    )


class AskResponse(BaseModel):
    """Returned by POST /ask."""

    query: str = Field(..., description="The original user query (echoed back).")
    answer: str = Field(..., description="LLM-generated answer based on retrieved context.")
    sources: list[str] = Field(
        ..., description="Raw text of the chunks used as context for the answer."
    )
    answered: bool = Field(
        ...,
        description=(
            "True if the model found an answer in the document context; "
            "False if it replied that the answer was not available."
        ),
    )
    latency_ms: float = Field(
        ..., description="End-to-end response time in milliseconds."
    )


# ── /analytics ────────────────────────────────────────────────────────────────

class FrequentQuery(BaseModel):
    query: str
    frequency: int


class UnansweredQuery(BaseModel):
    id: int
    query: str
    answer: str
    created_at: str


class VolumePoint(BaseModel):
    day: str
    count: int


class AnswerRate(BaseModel):
    total: int
    answered_count: int
    unanswered_count: int
    answer_rate_pct: float


class AnalyticsResponse(BaseModel):
    """Returned by GET /analytics."""

    avg_latency_ms: float = Field(
        ..., description="Average response latency across all logged queries."
    )
    most_frequent_queries: list[FrequentQuery] = Field(
        ..., description="Top queries ranked by frequency."
    )
    unanswered_queries: list[UnansweredQuery] = Field(
        ..., description="Queries where no answer was found in context."
    )
    query_volume_over_time: list[VolumePoint] = Field(
        ..., description="Daily query counts for a time-series chart."
    )
    answer_rate: AnswerRate = Field(
        ..., description="Overall counts and percentage of answered queries."
    )
