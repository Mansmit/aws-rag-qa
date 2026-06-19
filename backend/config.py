"""
backend/config.py
─────────────────
Single source-of-truth for every configuration value.

All values are read from environment variables (or .env via pydantic-settings).
Import the singleton `settings` object anywhere in the backend instead of
calling os.getenv() directly – this keeps all defaults in one place and makes
testing / overriding easy.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    # ── OpenAI ────────────────────────────────────────────────────────────────
    hf_api_key: str

    # The LLM used for answer generation 
    llm_model: str = "microsoft/Phi-3-mini-4k-instruct"

    # Embedding model – MUST stay consistent between ingestion and querying
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_collection_name: str = "aws_customer_agreement_rag"
    chroma_persist_dir: str = "./chroma_db"

    # ── Document ──────────────────────────────────────────────────────────────
    pdf_path: str = "./data/aws_customer_agreement.pdf"

    # ── RAG parameters ────────────────────────────────────────────────────────
    # chunk_size / chunk_overlap mirror the reference notebook exactly
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Number of chunks to retrieve for each user query
    retriever_top_k: int = 5

    # ── Server ────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",          # silently ignore unknown env vars
    )


# Single instance imported throughout the entire backend
settings = Settings()
