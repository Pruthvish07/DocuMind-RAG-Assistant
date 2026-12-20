"""Automated end-to-end test suite for DocuMind."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import app
from src.data_loader import (
    extract_pages_from_pdf,
    generate_sample_pdfs,
    ingest_bytes,
    load_documents,
)
from src.explain import format_citation_badge, run_full_benchmark
from src.model import DocuMindEngine


@pytest.fixture(scope="module")
def sample_engine() -> DocuMindEngine:
    generate_sample_pdfs(force=False)
    return DocuMindEngine(auto_load_samples=True)


def test_sample_pdfs_and_multibackend_ingestion(tmp_path: Path):
    paths = generate_sample_pdfs(output_dir=tmp_path / "samples", force=True)
    assert len(paths) == 3
    for p in paths:
        assert p.exists() and p.stat().st_size > 1500
        pages_pymupdf = extract_pages_from_pdf(p, backend="pymupdf")
        pages_pypdf = extract_pages_from_pdf(p, backend="pypdf")
        assert len(pages_pymupdf) >= 3
        assert len(pages_pypdf) >= 3

    chunks, summaries = load_documents(tmp_path / "samples")
    assert len(summaries) == 3
    assert len(chunks) >= 18
    assert all(c.page_number >= 1 for c in chunks)
    assert all(c.source.endswith(".pdf") for c in chunks)


def test_txt_and_markdown_ingestion_with_page_metadata():
    md_bytes = (
        b"# Section 1: Cloud Compliance\nAll backups use AES-256 encryption.\f"
        b"# Section 2: Retention\nAudit logs are stored for 36 months."
    )
    chunks, summary = ingest_bytes("policy_notes.md", md_bytes)
    assert summary["pages"] == 2
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert chunks[0].file_type == "md"


def test_hybrid_rag_grounding_and_citations(sample_engine: DocuMindEngine):
    resp = sample_engine.query(
        "What is the guaranteed monthly uptime and Severity 1 response time in the MSA?",
        api_key="",
        record_history=False,
    )
    assert resp.grounded is True
    assert resp.rejected_out_of_scope is False
    assert resp.mode == "extractive_fallback"
    assert resp.total_ms < 5000.0
    assert "99.95%" in resp.answer or "15 minutes" in resp.answer
    assert len(resp.citations) >= 1

    top_cit = resp.citations[0]
    assert top_cit["document"] == "Enterprise_Master_Services_Agreement.pdf"
    assert top_cit["page_number"] == 1
    assert "<mark>" in top_cit["highlighted_snippet"]
    assert "Page 1" in format_citation_badge(top_cit)


def test_multiturn_conversational_memory(sample_engine: DocuMindEngine):
    history = [
        {"role": "user", "content": "What is the security breach notification deadline in the MSA?"},
        {"role": "assistant", "content": "72 hours after confirming unauthorized access."},
    ]
    resp = sample_engine.query(
        "What about the liability cap for it?",
        chat_history=history,
        api_key="",
        record_history=False,
    )
    assert resp.grounded is True
    assert "context:" in resp.effective_query.lower()
    assert any(c["document"] == "Enterprise_Master_Services_Agreement.pdf" for c in resp.citations)


def test_zero_hallucination_guardrail_rejects_out_of_scope(sample_engine: DocuMindEngine):
    oos_queries = [
        "What is the recipe and oven temperature for baking sourdough bread?",
        "What is NVIDIA's closing stock price on NASDAQ today?",
        "Who won the 2022 FIFA World Cup final?",
    ]
    for q in oos_queries:
        resp = sample_engine.query(q, api_key="", record_history=False)
        assert resp.grounded is False
        assert resp.rejected_out_of_scope is True
        assert resp.citations == []
        assert resp.mode == "guardrail_refusal"


def test_automated_benchmark_outputs(sample_engine: DocuMindEngine, tmp_path: Path):
    metrics_file = tmp_path / "benchmark_metrics.json"
    assets_out = tmp_path / "assets"
    results = run_full_benchmark(
        engine=sample_engine,
        output_json=metrics_file,
        assets_dir=assets_out,
    )
    assert metrics_file.exists()
    assert (assets_out / "retrieval_benchmark.png").exists()
    assert (assets_out / "latency_and_guardrails.png").exists()

    summary = results["summary"]
    assert summary["sla_under_5s_pass"] is True
    assert summary["recall_at_3"] >= 0.75
    assert summary["out_of_scope_rejection_rate"] >= 0.80
    assert summary["citation_grounding_rate"] >= 0.90


def test_fastapi_endpoints():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "healthy"
        assert h_data["indexed_documents"] >= 3

        # Query in-scope
        q_resp = client.post(
            "/query",
            json={"query": "What encryption standard and KMS key rotation schedule are mandated?", "top_k": 3},
        )
        assert q_resp.status_code == 200
        q_data = q_resp.json()
        assert q_data["grounded"] is True
        assert q_data["total_ms"] < 5000.0
        assert len(q_data["citations"]) >= 1

        # Query out-of-scope
        oos_resp = client.post(
            "/query",
            json={"query": "What is the recipe for chocolate chip cookies?"},
        )
        assert oos_resp.status_code == 200
        assert oos_resp.json()["rejected_out_of_scope"] is True

        # Ingest custom TXT file
        ingest_resp = client.post(
            "/ingest",
            files={"files": ("custom_memo.txt", b"Section 1: Custom Vendor SLA\nVendor response SLA is 10 minutes.", "text/plain")},
            data={"load_samples": "false", "replace_existing": "false"},
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["ingested_documents"] == 1
        assert "ingestion_ms" in ingest_resp.json()

        # Verify custom uploaded doc is immediately searchable
        custom_q = client.post("/query", json={"query": "What is the Custom Vendor response SLA?"})
        assert custom_q.status_code == 200
        assert any(c["document"] == "custom_memo.txt" for c in custom_q.json()["citations"])

        # Reject invalid file type cleanly
        bad_ingest = client.post(
            "/ingest",
            files={"files": ("payload.exe", b"binary", "application/octet-stream")},
        )
        assert bad_ingest.status_code == 415
