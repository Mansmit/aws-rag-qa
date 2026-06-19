# AWS Customer Agreement RAG

This project is a Retrieval-Augmented Generation app that answers questions about the AWS Customer Agreement. It has three moving parts: a FastAPI backend, a Streamlit frontend, and local persistence for vector search plus analytics.

## What You Need

- Python 3.11+ recommended
- A Hugging Face access token with permission to call the hosted model endpoint
- The repository contents, including the PDF at `data/aws_customer_agreement.pdf`

## Setup

1. Clone the repository and open it in a terminal.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

4. Create a `.env` file in the repository root. Copy `.env.example` and set the token value:

```env
HF_API_KEY=hf_your_token_here
LLM_MODEL=microsoft/Phi-3-mini-4k-instruct
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_COLLECTION_NAME=aws_customer_agreement_rag
CHROMA_PERSIST_DIR=./chroma_db
PDF_PATH=./data/aws_customer_agreement.pdf
RETRIEVER_TOP_K=5
API_HOST=0.0.0.0
API_PORT=8000
```

## Run It

Start the backend first:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

In a second terminal, start the frontend:

```bash
streamlit run frontend/app.py
```

Open the Streamlit app in your browser and click **Ingest Document** in the sidebar. Ingestion must happen once before questions can be answered.

Optional: generate a realistic query log for the analytics tab by running:

```bash
python scripts/run_test_queries.py
```

## How the Pieces Fit Together

The Streamlit app is only a UI. It sends HTTP requests to the FastAPI backend at `http://localhost:8000`.

The backend owns all application logic:

- `POST /ingest` reads `data/aws_customer_agreement.pdf`, splits the text into chunks, embeds the chunks, and stores them in ChromaDB.
- `POST /ask` embeds the user question, retrieves the most relevant chunks from ChromaDB, sends the prompt to the hosted model, and returns the answer, source chunks, and latency.
- `GET /analytics` reads the SQLite query log and returns aggregate statistics for the dashboard.
- `GET /health` is a simple liveness check.

Persistent storage is local:

- Chroma data lives in `chroma_db/`
- Query analytics live in `query_logs.db`

## Key Design Decisions

- Chunking uses `CharacterTextSplitter` with `chunk_size=1000` and `chunk_overlap=200`. This keeps chunks large enough to preserve legal context while still fitting retrieval and prompt limits.
- Retrieval uses top-k similarity search, configured by `RETRIEVER_TOP_K` and defaulting to 5. That gives the model a small set of focused context chunks instead of the entire document.
- The embedding model is `sentence-transformers/all-MiniLM-L6-v2`. It is fast, lightweight, and good enough for semantic retrieval on a single-document corpus.
- The answer model is `microsoft/Phi-3-mini-4k-instruct` served through Hugging Face. That keeps the app simple: no local model hosting is required.
- SQLite is used for analytics because it requires no separate database service and is sufficient for query logging, answer rate, and latency reporting.
- The app returns raw source chunks with each answer so users can inspect the retrieved evidence directly.

## Assumptions

- The PDF at `data/aws_customer_agreement.pdf` is present and readable.
- The Hugging Face token in `.env` can access the configured hosted model.
- The app is used as a single-document RAG system; rerunning ingestion appends to the existing Chroma collection.
- Analytics only reflect questions asked through the `/ask` endpoint.

## Useful Commands

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
streamlit run frontend/app.py
python scripts/run_test_queries.py
```
