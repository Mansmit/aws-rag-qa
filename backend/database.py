"""
backend/database.py
───────────────────
Handles all SQLite interactions.

Schema (query_logs table)
─────────────────────────
id              INTEGER  PRIMARY KEY AUTOINCREMENT
query           TEXT     NOT NULL   – the raw user question
answer          TEXT     NOT NULL   – the LLM-generated answer
source_chunks   TEXT     NOT NULL   – JSON-serialised list of chunk strings returned
answered        INTEGER  NOT NULL   – 1 if answer found in context, 0 if not
latency_ms      REAL     NOT NULL   – end-to-end response time in milliseconds
created_at      TEXT     NOT NULL   – ISO-8601 UTC timestamp

Design decisions
─────────────────
• SQLite is used so there is zero infrastructure to set up.
• `answered` is stored as an INTEGER (0/1) because SQLite has no native BOOLEAN.
• `source_chunks` is JSON because SQLite has no array type.
• All analytics queries use only standard SQL (GROUP BY / COUNT / AVG) so the
  schema is trivially portable to PostgreSQL if needed later.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


# Path to the SQLite file – lives next to the backend package
DB_PATH = Path(__file__).parent.parent / "query_logs.db"


def get_connection() -> sqlite3.Connection:
    """Return a new SQLite connection with Row factory enabled."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row   # allows dict-like column access
    return conn


@contextmanager
def db_cursor():
    """Context manager: yields a cursor, commits on success, rolls back on error."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        yield cursor
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create the query_logs table if it does not already exist."""
    with db_cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS query_logs (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                query         TEXT    NOT NULL,
                answer        TEXT    NOT NULL,
                source_chunks TEXT    NOT NULL,
                answered      INTEGER NOT NULL DEFAULT 1,
                latency_ms    REAL    NOT NULL,
                created_at    TEXT    NOT NULL
            )
            """
        )


def log_query(
    *,
    query: str,
    answer: str,
    source_chunks: list[str],
    answered: bool,
    latency_ms: float,
) -> int:
    """
    Insert one query-log row and return the new row id.

    Parameters
    ----------
    query        : the user's raw question
    answer       : the LLM-generated answer
    source_chunks: list of chunk text strings used as context
    answered     : True if the model found an answer in context
    latency_ms   : total response time in milliseconds
    """
    created_at = datetime.now(timezone.utc).isoformat()
    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO query_logs
                (query, answer, source_chunks, answered, latency_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                query,
                answer,
                json.dumps(source_chunks),
                int(answered),
                latency_ms,
                created_at,
            ),
        )
        return cur.lastrowid  # type: ignore[return-value]


# ── Analytics queries ──────────────────────────────────────────────────────────

def get_most_frequent_queries(limit: int = 10) -> list[dict]:
    """
    Return the top-N most frequently asked questions.
    Groups by exact query text; counts occurrences.
    """
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT query, COUNT(*) AS frequency
            FROM query_logs
            GROUP BY query
            ORDER BY frequency DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]


def get_unanswered_queries(limit: int = 20) -> list[dict]:
    """Return queries where the model reported no answer found in context."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, query, answer, created_at
            FROM query_logs
            WHERE answered = 0
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]


def get_average_latency() -> float:
    """Return the average response latency in milliseconds across all queries."""
    with db_cursor() as cur:
        cur.execute("SELECT AVG(latency_ms) AS avg_latency FROM query_logs")
        row = cur.fetchone()
        return round(row["avg_latency"] or 0.0, 2)


def get_query_volume_over_time() -> list[dict]:
    """
    Return daily query counts, useful for a time-series chart on the dashboard.
    Uses SQLite's date() function to group by calendar day.
    """
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT date(created_at) AS day, COUNT(*) AS count
            FROM query_logs
            GROUP BY day
            ORDER BY day ASC
            """
        )
        return [dict(row) for row in cur.fetchall()]


def get_answer_rate() -> dict:
    """Return counts of answered vs unanswered queries and the overall rate."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*)                                   AS total,
                SUM(answered)                              AS answered_count,
                COUNT(*) - SUM(answered)                   AS unanswered_count,
                ROUND(AVG(answered) * 100.0, 1)            AS answer_rate_pct
            FROM query_logs
            """
        )
        row = cur.fetchone()
        return dict(row)
