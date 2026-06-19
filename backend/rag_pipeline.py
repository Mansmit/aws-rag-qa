"""
backend/rag_pipeline.py
────────────────────────
Core RAG pipeline.

This module mirrors the reference notebook (08thMarch_RAG_Dev.ipynb) exactly:

  Notebook                        →  This module
  ─────────────────────────────────────────────────────────────────────────────
  OpenAIEmbeddings(model=...)     →  _build_embedding_model()
  Chroma(collection_name=...,     →  _build_vector_store()
         embedding_function=...)
  CharacterTextSplitter(          →  ingest_pdf() – splits the PDF text
      chunk_size=1000,
      chunk_overlap=200,
      length_function=len)
  vector_store.add_documents(text)→  ingest_pdf()
  vector_store.as_retriever()     →  _build_retriever()
  ChatOpenAI(model=...)           →  _build_llm()
  PromptTemplate.from_template(…) →  _build_prompt()
  format_docs(docs)               →  format_docs()
  rag_chain = (                   →  RAGPipeline.ask()
      {"context": retriever | format_docs,
       "query": RunnablePassthrough()}
      | prompt | llm | StrOutputParser())

The only additions required by the assignment are:
  • PDF loading (PyPDF instead of a plain text file).
  • Source-chunk extraction so they can be returned in the API response.
  • An `answered` flag for queries where no context was found.
"""

import os
from typing import Any

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage
from backend.config import settings
from langchain_core.prompts import ChatPromptTemplate

# ── Sentinel phrase used inside the prompt so we can detect "not found" answers
#_NO_ANSWER_SENTINEL = "I'm sorry, but I don't know the answer to that question based on the provided context."
_FOUND_TAG = "[ANSWER_FOUND]"
_NOT_FOUND_TAG = "[ANSWER_NOT_FOUND]"

# ── RAG prompt template – mirrors the notebook's template exactly ──────────────
_PROMPT_TEMPLATE = (
    "Use the context provided to answer the user's question. "
    "If you don't know the answer based on context provided, tell the user "
    "you don't know the answer based on the context and that you are sorry.\n\n"
    "context: {context}\n\n"
    "question: {query}\n\n"
    "answer:\n"
)


# ── Helper builders (one responsibility each – Single Responsibility Principle) ─

def _build_embedding_model() -> HuggingFaceEmbeddings:
    """
    Instantiate the Huggingface embedding model.
    
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        
    )


def _build_vector_store(embedding: HuggingFaceEmbeddings) -> Chroma:
    """
    Create or load the persistent ChromaDB vector store.
    Mirrors:
        vector_store = Chroma(
            collection_name="dev_08thmarch_rag",
            embedding_function=embedding
        )
    We add persist_directory so the index survives between server restarts.
    """
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embedding,
        persist_directory=settings.chroma_persist_dir,
    )


import langchain_huggingface
print("langchain_huggingface:", langchain_huggingface.__file__)



print("HF Endpoint Class:", HuggingFaceEndpoint)


def _build_llm():
    endpoint = HuggingFaceEndpoint(
        repo_id=settings.llm_model,
        huggingfacehub_api_token=settings.hf_api_key,
        task="text-generation",
        max_new_tokens=512,
        temperature=0.2,
    )

    return ChatHuggingFace(llm=endpoint)


def _build_prompt() -> ChatPromptTemplate:
    """
    Build the RAG prompt template.

    Uses ChatPromptTemplate (instead of plain PromptTemplate) for compatibility
    with chat-completion-style LLMs that expect message-formatted input rather
    than a single raw string. from_template() wraps the string below as a
    single HumanMessage — {context} and {query} are filled in the same way
    as with PromptTemplate.
    """
    return ChatPromptTemplate.from_template(
        "Use the context provided to answer the user's question.\n\n"
        "You MUST start your response with exactly one of these two tags on its "
        "own first line, with nothing else on that line:\n"
        f"  {_FOUND_TAG}     — if the context contains enough information to answer\n"
        f"  {_NOT_FOUND_TAG} — if the context does NOT contain the answer\n\n"
        "After the tag line, write the answer itself on the following line(s). "
        f"If you used {_NOT_FOUND_TAG}, politely tell the user the document does "
        "not contain this information.\n\n"
        "Do not include the tag anywhere except as the first line. "
        "Do not invent information that is not in the context.\n\n"
        "context: {context}\n\n"
        "question: {query}\n\n"
        "answer:\n"
    )


def format_docs(docs: list) -> str:
    """
    Join retrieved Document objects into a single context string.
    Mirrors: def format_docs(docs): return "\\n\\n".join(x.page_content for x in docs)
    """
    return "\n\n".join(doc.page_content for doc in docs)


def parse_tagged_answer(raw_answer: str) -> tuple[str, bool]:
    """
    Parse the LLM's raw output into (clean_answer, answered).

    Expected raw_answer format (per the prompt instructions):
        [ANSWER_FOUND]
        <answer text>
    or
        [ANSWER_NOT_FOUND]
        <explanation that the doc doesn't contain this>

    This is far more reliable than substring-matching a natural-language
    sentence, because we control the exact tag and only need to check for
    its presence at the start of the response — no dependency on the model
    phrasing a "not found" sentence exactly one way.

    Falls back to `answered=True` (with the tag stripped if present anywhere)
    if the model doesn't emit a recognised tag at all, since most untagged
    responses are still genuine attempts at an answer rather than refusals.
    """
    stripped = raw_answer.strip()
    # Case-insensitive check on the tag only (LLMs occasionally vary casing
    # even when explicitly instructed) — the returned answer text keeps its
    # original casing.
    upper_stripped = stripped.upper()

    if upper_stripped.startswith(_NOT_FOUND_TAG.upper()):
        clean = stripped[len(_NOT_FOUND_TAG):].strip()
        return clean, False

    if upper_stripped.startswith(_FOUND_TAG.upper()):
        clean = stripped[len(_FOUND_TAG):].strip()
        return clean, True

    # Model didn't follow the tag instruction — return the raw text as-is
    # and default to "answered=True" since we cannot prove otherwise.
    return stripped, True



def _load_pdf_text(pdf_path: str) -> str:
    """
    Extract all text from the PDF using PyPDF.
    The notebook used a plain .txt file; we replicate the same result by
    reading each page and joining with newlines.
    """
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


# ── Main pipeline class ────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Encapsulates the entire RAG lifecycle:
      1. build / reuse vector store
      2. ingest a PDF (chunking + embedding + storing)
      3. answer queries with source chunks

    This class is designed as a singleton (see module-level `pipeline` below).
    Callers should use `pipeline.ingest_pdf()` and `pipeline.ask()`.
    """

    def __init__(self) -> None:
        # Set the API key in the environment (required by some LangChain internals)
        #os.environ["HUGGINGFACEHUB_API_TOKEN"] = settings.hf_api_key

        self._embedding =_build_embedding_model()

        self._vector_store = _build_vector_store(self._embedding)
        self._llm = _build_llm()
        self._prompt = _build_prompt()

        # Track whether any documents have been ingested in this session
        self._ingested: bool = self._has_existing_documents()

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _has_existing_documents(self) -> bool:
        """Return True if the ChromaDB collection already contains documents."""
        try:
            return self._vector_store._collection.count() > 0
        except Exception:
            return False

    def _build_retriever(self):
        """
        Create the retriever.
        Mirrors: retriver = vector_store.as_retriever()
        We add search_kwargs to honour the configured top-k value.
        """
        return self._vector_store.as_retriever(
            search_kwargs={"k":4}
        )

    # ── Public interface ───────────────────────────────────────────────────────

    def ingest_pdf(self, pdf_path: str | None = None) -> int:
        """
        Parse, chunk, embed, and store the PDF document.

        Steps (mirroring the notebook):
          1. Read PDF text  (replaces: files = f.read() from a .txt)
          2. RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
          3. text_splitter.create_documents([files])
          4. ids = vector_store.add_documents(text)

        Returns the number of chunks stored.
        """
        path = pdf_path or settings.pdf_path

        # 1. Load raw text from PDF
        raw_text = _load_pdf_text(path)

        # 2–3. Split – exactly as in the notebook
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,      # 1000
            chunk_overlap=settings.chunk_overlap,  # 200
            length_function=len,
        )
        documents = text_splitter.create_documents([raw_text])

        # 4. Store in ChromaDB and mark as ingested
        try:
            self._vector_store.delete_collection()
            self._vector_store = _build_vector_store(self._embedding)
        except Exception as e:
            print(f"Collection cleanup failed: {e}")
        ids = self._vector_store.add_documents(documents)
        self._ingested = True

        return len(ids)

    def ask(self, query: str) -> dict[str, Any]:
        """
        Run the full RAG pipeline for a user query.

        Pipeline (mirrors the notebook's rag_chain):
          {"context": retriever | format_docs, "query": RunnablePassthrough()}
          | custom_rag_template
          | llm
          | StrOutputParser()

        Additionally retrieves raw source chunks (not in the notebook) so we
        can return them to the API caller and log them to SQLite.

        Returns
        -------
        {
            "answer"      : str,
            "sources"     : list[str],   # raw chunk texts
            "answered"    : bool,        # False if model said "I don't know"
        }

        Raises
        ------
        RuntimeError if no documents have been ingested yet.
        """
        if not self._ingested:
            raise RuntimeError(
                "No documents have been ingested yet. "
                "Call POST /ingest before querying."
            )

        retriever = self._build_retriever()

        # Retrieve the source documents so we can expose them in the response
        source_docs = retriever.invoke(query)
        source_chunks: list[str] = [doc.page_content for doc in source_docs]

        # Build the RAG chain – identical to the notebook
        rag_chain = (
            {"context": retriever | format_docs, "query": RunnablePassthrough()}
            | self._prompt
            | self._llm
            | StrOutputParser()
        )

        raw_answer: str = rag_chain.invoke(query)

        # Detect "not found" answers using the sentinel phrase
        #answered = _NO_ANSWER_SENTINEL.lower() not in answer.lower()
        answer, answered = parse_tagged_answer(raw_answer)
        print("found:",answered)


        return {
            "answer": answer,
            "sources": source_chunks,
            "answered": answered,
        }


# ── Module-level singleton ─────────────────────────────────────────────────────
# FastAPI startup creates this once; all endpoints share the same instance.
pipeline = RAGPipeline()
