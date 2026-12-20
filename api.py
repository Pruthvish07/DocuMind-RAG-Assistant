"""
DocuMind FastAPI Microservice.

Exposes enterprise document ingestion, hybrid RAG querying with verifiable
page-level citations, live system telemetry, and benchmark diagnostics.
Endpoints:
    GET  /health
    POST /ingest
    POST /query
    GET  /documents
    GET  /benchmark
"""

from __future__ import annotations

import inspect
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import psutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.data_loader import SUPPORTED_EXTENSIONS, ingest_uploaded_files
from src.explain import run_full_benchmark
from src.model import DocuMindEngine

_START_TIME = time.time()
_PROCESS = psutil.Process(os.getpid())
_engine: DocuMindEngine | None = None


def get_engine() -> DocuMindEngine:
    global _engine
    if _engine is None:
        _engine = DocuMindEngine(auto_load_samples=True)
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()
    yield


_fastapi_kwargs: dict[str, Any] = {
    "title": "DocuMind Enterprise RAG API",
    "description": (
        "Hybrid Dense+BM25 Retrieval-Augmented Document Intelligence Service "
        "with Zero-Hallucination Guardrails and Verifiable Page-Level Citations."
    ),
    "version": "1.0.0",
    "lifespan": lifespan,
}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_kwargs["telemetry"] = {"tracing": False, "logs": False, "metering": False}

app = FastAPI(**_fastapi_kwargs)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language enterprise question.")
    top_k: int = Field(default=4, ge=1, le=12, description="Number of chunks to retrieve.")
    alpha_dense: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Weight of dense semantic rank vs sparse BM25 rank in RRF.",
    )
    min_relevance: float = Field(
        default=0.42,
        ge=0.0,
        le=1.0,
        description="Minimum relevance score required to bypass zero-hallucination refusal.",
    )
    gemini_model: str | None = Field(
        default=None,
        description="Optional Gemini model override (e.g., gemini-3.8-flash or gemini-4-neon).",
    )
    chat_history: list[ChatTurn] = Field(
        default_factory=list,
        description="Optional multi-turn conversation history for follow-up contextualization.",
    )


class CitationItem(BaseModel):
    document: str
    page_number: int
    total_pages: int
    section: str
    chunk_id: str
    relevance_score: float
    dense_score: float
    bm25_score: float
    rrf_score: float
    keyword_overlap: float
    snippet: str
    highlighted_snippet: str
    citation_tag: str


class QueryAPIResponse(BaseModel):
    query: str
    effective_query: str
    answer: str
    grounded: bool
    rejected_out_of_scope: bool
    refusal_reason: str | None = None
    mode: str
    model_name: str
    top_relevance: float
    citations: list[CitationItem]
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    telemetry: dict[str, Any]


class IngestResponse(BaseModel):
    status: str
    ingested_documents: int
    total_indexed_documents: int
    total_indexed_chunks: int
    ingestion_ms: float
    documents: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    uptime_seconds: float
    llm_mode: str
    gemini_model: str
    embedding_backend: str
    indexed_documents: int
    indexed_chunks: int
    cpu_percent: float
    ram_mb: float


def _system_telemetry() -> dict[str, Any]:
    mem_mb = _PROCESS.memory_info().rss / (1024 * 1024)
    cpu_pct = psutil.cpu_percent(interval=None)
    return {
        "cpu_percent": round(float(cpu_pct), 2),
        "ram_mb": round(float(mem_mb), 2),
        "uptime_seconds": round(time.time() - _START_TIME, 2),
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    engine = get_engine()
    stats = engine.get_corpus_stats()
    tel = _system_telemetry()
    return HealthResponse(
        status="healthy",
        service="documind-rag-api",
        version="1.0.0",
        uptime_seconds=tel["uptime_seconds"],
        llm_mode="gemini_api" if stats["gemini_configured"] else "extractive_fallback",
        gemini_model=stats["gemini_model"],
        embedding_backend=stats["embedding_backend"],
        indexed_documents=stats["documents"],
        indexed_chunks=stats["chunks"],
        cpu_percent=tel["cpu_percent"],
        ram_mb=tel["ram_mb"],
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_documents(
    files: list[UploadFile] = File(default=[]),
    load_samples: bool = Form(default=False),
    replace_existing: bool = Form(default=False),
    chunk_size: int = Form(default=750),
    chunk_overlap: int = Form(default=120),
) -> IngestResponse:
    t0 = time.perf_counter()
    engine = get_engine()

    if not files and not load_samples:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one file upload or set load_samples=true.",
        )

    ingested_summaries: list[dict[str, Any]] = []

    if load_samples:
        sample_summaries = engine.load_sample_corpus()
        ingested_summaries.extend(sample_summaries)

    if files:
        payloads: list[tuple[str, bytes]] = []
        for up in files:
            fname = up.filename or "document.pdf"
            ext = Path(fname).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported file type '{ext}' for '{fname}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
                )
            content = await up.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"Uploaded file '{fname}' is empty.")
            payloads.append((fname, content))

        new_chunks, new_summaries = ingest_uploaded_files(
            payloads,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if replace_existing and not load_samples:
            engine.index_chunks(new_chunks, new_summaries)
        else:
            engine.add_chunks(new_chunks, new_summaries)
        ingested_summaries.extend(new_summaries)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stats = engine.get_corpus_stats()
    return IngestResponse(
        status="indexed",
        ingested_documents=len(ingested_summaries),
        total_indexed_documents=stats["documents"],
        total_indexed_chunks=stats["chunks"],
        ingestion_ms=elapsed_ms,
        documents=ingested_summaries,
    )


@app.post("/query", response_model=QueryAPIResponse, tags=["RAG Query"])
def query_documents(request: QueryRequest) -> QueryAPIResponse:
    engine = get_engine()
    if not engine.chunks:
        raise HTTPException(
            status_code=409,
            detail="No documents are indexed. Call POST /ingest first.",
        )

    history = [turn.model_dump() for turn in request.chat_history]
    resp = engine.query(
        user_query=request.query,
        top_k=request.top_k,
        alpha_dense=request.alpha_dense,
        min_relevance=request.min_relevance,
        chat_history=history,
        gemini_model=request.gemini_model,
        record_history=False,
    )

    tel = _system_telemetry()
    tel.update(resp.metadata)

    return QueryAPIResponse(
        query=resp.query,
        effective_query=resp.effective_query,
        answer=resp.answer,
        grounded=resp.grounded,
        rejected_out_of_scope=resp.rejected_out_of_scope,
        refusal_reason=resp.refusal_reason,
        mode=resp.mode,
        model_name=resp.model_name,
        top_relevance=resp.top_relevance,
        citations=[CitationItem(**c) for c in resp.citations],
        retrieval_ms=resp.retrieval_ms,
        generation_ms=resp.generation_ms,
        total_ms=resp.total_ms,
        telemetry=tel,
    )


@app.get("/documents", tags=["System"])
def list_indexed_documents() -> dict[str, Any]:
    return get_engine().get_corpus_stats()


@app.get("/benchmark", tags=["Evaluation"])
def get_benchmark_metrics(refresh: bool = False) -> dict[str, Any]:
    metrics_path = Path("models/benchmark_metrics.json")
    if metrics_path.exists() and not refresh:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return run_full_benchmark(engine=get_engine())
