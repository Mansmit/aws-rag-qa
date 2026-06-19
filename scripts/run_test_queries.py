"""
scripts/run_test_queries.py
────────────────────────────
Sends 30+ test queries to the /ask endpoint and prints results.

Run AFTER the FastAPI server is started AND the document has been ingested:
    python scripts/run_test_queries.py

The assignment requires at least 30 queries (a mix of answerable and
out-of-scope) so the SQLite logs table has realistic data for analytics.
"""

import json
import sys
import time

import requests

API_BASE = "http://localhost:8000"

# ── 30 test queries (25 answerable + 7 out-of-scope) ─────────────────────────
TEST_QUERIES: list[str] = [
    # --- Answerable queries (about the AWS Customer Agreement) ---
    "What is the AWS Customer Agreement?",
    "Who are the parties involved in the AWS Customer Agreement?",
    "What services does AWS provide under this agreement?",
    "What are the payment terms in the AWS Customer Agreement?",
    "Can AWS suspend my account?",
    "Under what conditions can AWS terminate the agreement?",
    "What is AWS's liability limitation?",
    "Does the agreement cover intellectual property rights?",
    "What happens to my data if I cancel my AWS account?",
    "Are there any restrictions on how I can use AWS services?",
    "What is the governing law for the AWS Customer Agreement?",
    "Does AWS offer any service level agreements?",
    "What are my responsibilities as an AWS customer?",
    "Can I transfer my AWS account to someone else?",
    "What is the AWS acceptable use policy?",
    "How does AWS handle disputes?",
    "What are the confidentiality obligations in the agreement?",
    "Does the agreement allow AWS to change its services?",
    "What indemnification does the agreement provide?",
    "Are third-party services covered by this agreement?",
    "What are the data privacy obligations under the agreement?",
    "How does AWS define 'Losses' in the agreement?",
    "Can I use AWS services outside the United States?",
    "What is the term of the AWS Customer Agreement?",
    "How does the agreement address force majeure events?",
    # --- Out-of-scope / unanswerable queries ---
    "Who is the current CEO of Amazon?",
    "What is the price of a gallon of milk?",
    "Tell me about the history of the Roman Empire.",
    "What movies won the Oscar last year?",
    "How do I bake a chocolate cake?",
    "What is the population of India in 2024?",
    "Who invented the telephone?",
]


def run_queries() -> None:
    print(f"\n{'='*60}")
    print(f"  Sending {len(TEST_QUERIES)} test queries to {API_BASE}/ask")
    print(f"{'='*60}\n")

    results = []
    for i, query in enumerate(TEST_QUERIES, 1):
        try:
            resp = requests.post(
                f"{API_BASE}/ask",
                json={"query": query},
                timeout=120,
            )
            if resp.status_code == 200:
                data = resp.json()
                status_icon = "✅" if data["answered"] else "❓"
                print(
                    f"[{i:02d}] {status_icon}  {query[:70]!r}"
                    f"  ({data['latency_ms']:.0f} ms)"
                )
                results.append(data)
            else:
                print(f"[{i:02d}] ❌  HTTP {resp.status_code}: {resp.text[:80]}")
        except requests.exceptions.ConnectionError:
            print("❌  Cannot connect to the API. Is FastAPI running?")
            sys.exit(1)

        # Small delay to avoid hammering the OpenAI rate limit
        time.sleep(0.5)

    answered = sum(1 for r in results if r.get("answered"))
    unanswered = len(results) - answered
    avg_ms = sum(r["latency_ms"] for r in results) / len(results) if results else 0

    print(f"\n{'='*60}")
    print(f"  Done. {answered} answered | {unanswered} not found | avg {avg_ms:.0f} ms")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_queries()
