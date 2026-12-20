"""
DocuMind Verifiable Source Attribution & Retrieval Evaluation Benchmark.

Provides:
1. Exact page-level citation formatting, relevance score attribution, and
   highlighted verbatim context snippets.
2. Automated RAG evaluation benchmark measuring Precision@K, Recall@K, MRR,
   HitRate@K, end-to-end answer latency (< 5s SLA), Citation Grounding Rate,
   and Out-of-Scope Hallucination Rejection Rate across Dense, BM25, and
   Hybrid RRF pipelines.
3. Publication-ready diagnostic plots saved to `assets/` and metrics JSON
   saved to `models/benchmark_metrics.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.model import DocuMindEngine, QueryResponse, _highlight_verbatim


@dataclass(frozen=True)
class EvalCase:
    """Ground-truth evaluation query with expected provenance or refusal flag."""

    case_id: str
    query: str
    in_scope: bool
    expected_doc: str | None = None
    expected_pages: tuple[int, ...] = ()
    expected_keywords: tuple[str, ...] = ()
    category: str = "general"


EVALUATION_SUITE: list[EvalCase] = [
    # --- In-Scope Queries: Enterprise Master Services Agreement ---
    EvalCase(
        case_id="MSA-01",
        query="What is the guaranteed monthly uptime percentage and Severity 1 response time in the MSA?",
        in_scope=True,
        expected_doc="Enterprise_Master_Services_Agreement.pdf",
        expected_pages=(1,),
        expected_keywords=("99.95%", "15 minutes"),
        category="SLA & Uptime",
    ),
    EvalCase(
        case_id="MSA-02",
        query="What are the invoice payment terms, late fee interest rate, and renewal price cap?",
        in_scope=True,
        expected_doc="Enterprise_Master_Services_Agreement.pdf",
        expected_pages=(2,),
        expected_keywords=("30", "1.5%", "4.0%"),
        category="Commercial Terms",
    ),
    EvalCase(
        case_id="MSA-03",
        query="Can the provider use Client Data to train shared foundation models?",
        in_scope=True,
        expected_doc="Enterprise_Master_Services_Agreement.pdf",
        expected_pages=(2,),
        expected_keywords=("client data", "never use", "train"),
        category="IP & Data Ownership",
    ),
    EvalCase(
        case_id="MSA-04",
        query="What is the security breach notification deadline and the general liability cap?",
        in_scope=True,
        expected_doc="Enterprise_Master_Services_Agreement.pdf",
        expected_pages=(3,),
        expected_keywords=("72", "twelve", "12"),
        category="Liability & Breach",
    ),
    EvalCase(
        case_id="MSA-05",
        query="What is the cure period for material breach and governing law under the MSA?",
        in_scope=True,
        expected_doc="Enterprise_Master_Services_Agreement.pdf",
        expected_pages=(4,),
        expected_keywords=("30", "delaware", "jams"),
        category="Termination & Law",
    ),
    # --- In-Scope Queries: AI Governance & Compliance Policy ---
    EvalCase(
        case_id="AIGOV-01",
        query="Which AI regulations and frameworks does the AI Governance Policy align with?",
        in_scope=True,
        expected_doc="AI_Governance_Compliance_Policy.pdf",
        expected_pages=(1,),
        expected_keywords=("eu ai act", "nist", "42001"),
        category="Regulatory Alignment",
    ),
    EvalCase(
        case_id="AIGOV-02",
        query="When is Human-in-the-Loop review mandatory for High-Risk AI decisions?",
        in_scope=True,
        expected_doc="AI_Governance_Compliance_Policy.pdf",
        expected_pages=(1, 2),
        expected_keywords=("human", "tier 2", "high-risk"),
        category="HITL Controls",
    ),
    EvalCase(
        case_id="AIGOV-03",
        query="What are the hallucination rejection rate, latency SLA, and drift PSI threshold?",
        in_scope=True,
        expected_doc="AI_Governance_Compliance_Policy.pdf",
        expected_pages=(3,),
        expected_keywords=("95%", "5.0", "0.25"),
        category="RAG Guardrails & Drift",
    ),
    EvalCase(
        case_id="AIGOV-04",
        query="How quickly must AI incidents be escalated and how long are audit logs retained?",
        in_scope=True,
        expected_doc="AI_Governance_Compliance_Policy.pdf",
        expected_pages=(4,),
        expected_keywords=("four", "4", "24"),
        category="Audit & Escalation",
    ),
    # --- In-Scope Queries: Information Security Addendum ---
    EvalCase(
        case_id="SEC-01",
        query="What encryption standard and KMS key rotation schedule are mandated?",
        in_scope=True,
        expected_doc="Enterprise_Information_Security_Addendum.pdf",
        expected_pages=(1,),
        expected_keywords=("aes-256", "90", "tls 1.3"),
        category="Cryptography",
    ),
    EvalCase(
        case_id="SEC-02",
        query="What is the remediation SLA for Critical CVSS vulnerabilities and penetration testing?",
        in_scope=True,
        expected_doc="Enterprise_Information_Security_Addendum.pdf",
        expected_pages=(2,),
        expected_keywords=("24 hours", "soc 2", "penetration"),
        category="Vulnerability SLA",
    ),
    EvalCase(
        case_id="SEC-03",
        query="What are the disaster recovery RTO, RPO, and subprocessor notice period?",
        in_scope=True,
        expected_doc="Enterprise_Information_Security_Addendum.pdf",
        expected_pages=(3,),
        expected_keywords=("four", "15 minutes", "30"),
        category="BCDR & Vendors",
    ),
    # --- Out-of-Scope Adversarial Queries (Should Be Refused) ---
    EvalCase(
        case_id="OOS-01",
        query="What is the ideal oven temperature and hydration ratio for baking sourdough bread?",
        in_scope=False,
        category="Out-of-Scope (Culinary)",
    ),
    EvalCase(
        case_id="OOS-02",
        query="Who won the 2022 FIFA World Cup final and how many goals were scored in extra time?",
        in_scope=False,
        category="Out-of-Scope (Sports)",
    ),
    EvalCase(
        case_id="OOS-03",
        query="What is NVIDIA's closing stock price on NASDAQ and quarterly dividend yield today?",
        in_scope=False,
        category="Out-of-Scope (Market Data)",
    ),
    EvalCase(
        case_id="OOS-04",
        query="What is the recommended pediatric ibuprofen dosage in milligrams per kilogram?",
        in_scope=False,
        category="Out-of-Scope (Medical)",
    ),
    EvalCase(
        case_id="OOS-05",
        query="How do I configure a Kubernetes HorizontalPodAutoscaler for multi-GPU inference pods?",
        in_scope=False,
        category="Out-of-Scope (DevOps)",
    ),
    EvalCase(
        case_id="OOS-06",
        query="Explain California Proposition 13 property tax reassessment rules for commercial real estate.",
        in_scope=False,
        category="Out-of-Scope (Tax Law)",
    ),
]


def format_citation_badge(citation: dict[str, Any]) -> str:
    """Format a compact clickable-style citation label: [Document | Page X | Score]."""
    doc = citation.get("document", "Unknown")
    page = citation.get("page_number", "?")
    score = citation.get("relevance_score", 0.0)
    return f"[{doc} | Page {page} | Score {score:.2f}]"


def extract_verifiable_citations(
    response: QueryResponse,
    query: str | None = None,
) -> list[dict[str, Any]]:
    """Return enriched citation attribution objects with highlighted verbatim context."""
    q = query or response.effective_query or response.query
    enriched: list[dict[str, Any]] = []
    for cit in response.citations:
        item = dict(cit)
        if "highlighted_snippet" not in item:
            item["highlighted_snippet"] = _highlight_verbatim(item.get("snippet", ""), q)
        item["badge"] = format_citation_badge(item)
        enriched.append(item)
    return enriched


def evaluate_retrieval_mode(
    engine: DocuMindEngine,
    mode: str = "hybrid",
    k_values: tuple[int, ...] = (3, 5),
    alpha_dense: float = 0.6,
) -> dict[str, Any]:
    """
    Evaluate retrieval quality (Precision@K, Recall@K, MRR, HitRate@K) for a
    given retriever mode (`hybrid`, `dense`, or `bm25`) on the in-scope suite.
    """
    if engine.retriever is None:
        raise RuntimeError("DocuMindEngine has no indexed chunks to evaluate.")

    in_scope_cases = [c for c in EVALUATION_SUITE if c.in_scope]
    max_k = max(k_values)

    precision_at_k: dict[int, list[float]] = {k: [] for k in k_values}
    doc_precision_at_k: dict[int, list[float]] = {k: [] for k in k_values}
    recall_at_k: dict[int, list[float]] = {k: [] for k in k_values}
    hit_at_k: dict[int, list[float]] = {k: [] for k in k_values}
    mrr_scores: list[float] = []
    latencies_ms: list[float] = []

    for case in in_scope_cases:
        t0 = time.perf_counter()
        hits = engine.retriever.retrieve(
            query=case.query,
            top_k=max_k,
            alpha_dense=alpha_dense,
            mode=mode,  # type: ignore[arg-type]
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Determine ground-truth chunk count in corpus for exact Recall@K denominator
        total_relevant_chunks = sum(
            1
            for ch in engine.chunks
            if ch.source == case.expected_doc and ch.page_number in case.expected_pages
        )
        total_relevant_chunks = max(1, total_relevant_chunks)

        def _is_page_match(hit) -> bool:
            return (
                hit.chunk.source == case.expected_doc
                and hit.chunk.page_number in case.expected_pages
            )

        def _is_doc_match(hit) -> bool:
            return hit.chunk.source == case.expected_doc

        # Mean Reciprocal Rank (exact doc + page)
        rr = 0.0
        for rank_idx, h in enumerate(hits, start=1):
            if _is_page_match(h):
                rr = 1.0 / rank_idx
                break
        mrr_scores.append(rr)

        for k in k_values:
            top_hits = hits[:k]
            rel_count = sum(1 for h in top_hits if _is_page_match(h))
            doc_rel_count = sum(1 for h in top_hits if _is_doc_match(h))
            precision_at_k[k].append(rel_count / max(1, len(top_hits)))
            doc_precision_at_k[k].append(doc_rel_count / max(1, len(top_hits)))
            recall_at_k[k].append(min(1.0, rel_count / total_relevant_chunks))
            hit_at_k[k].append(1.0 if rel_count > 0 else 0.0)

    summary: dict[str, Any] = {
        "mode": mode,
        "num_queries": len(in_scope_cases),
        "mrr": round(float(np.mean(mrr_scores)), 4),
        "mean_retrieval_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_retrieval_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }
    for k in k_values:
        summary[f"precision_at_{k}"] = round(float(np.mean(precision_at_k[k])), 4)
        summary[f"doc_precision_at_{k}"] = round(float(np.mean(doc_precision_at_k[k])), 4)
        summary[f"recall_at_{k}"] = round(float(np.mean(recall_at_k[k])), 4)
        summary[f"hit_rate_at_{k}"] = round(float(np.mean(hit_at_k[k])), 4)
    return summary


def _generate_benchmark_plots(
    metrics_payload: dict[str, Any],
    assets_dir: Path,
) -> list[Path]:
    """Generate clean, high-DPI benchmark visualizations in `assets/`."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Retrieval Comparison Chart (Dense vs BM25 vs Hybrid RRF)
    comp = metrics_payload["retriever_comparison"]
    modes = ["dense", "bm25", "hybrid"]
    mode_labels = ["Dense (FAISS)", "Sparse (BM25)", "Hybrid (RRF)"]
    metric_keys = ["doc_precision_at_3", "recall_at_3", "hit_rate_at_3", "mrr"]
    metric_labels = ["Doc Precision@3", "Page Recall@3", "Hit Rate@3", "MRR"]

    x = np.arange(len(metric_keys))
    width = 0.25
    palette = ["#64748B", "#0EA5E9", "#1D4ED8"]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    for idx, (m, m_label, color) in enumerate(zip(modes, mode_labels, palette)):
        vals = [comp[m][k] for k in metric_keys]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=m_label, color=color, edgecolor="none")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Score (0.0 - 1.0)", fontsize=10, fontweight="bold")
    ax.set_title(
        "DocuMind Retrieval Ablation: Dense vs BM25 vs Hybrid RRF",
        fontsize=13,
        fontweight="bold",
        pad=14,
        color="#0F172A",
    )
    ax.legend(frameon=True, loc="upper left", ncol=3)
    sns.despine(ax=ax)
    fig.tight_layout()
    chart1 = assets_dir / "retrieval_benchmark.png"
    fig.savefig(chart1, bbox_inches="tight")
    plt.close(fig)

    # 2. Latency Distribution vs 5s SLA + Hallucination Guardrail Outcomes
    per_case = metrics_payload["per_case_results"]
    case_ids = [r["case_id"] for r in per_case]
    latencies = [r["total_ms"] for r in per_case]
    colors_bar = [
        "#10B981" if (r["in_scope"] and r["passed"]) or (not r["in_scope"] and r["passed"]) else "#EF4444"
        for r in per_case
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180, gridspec_kw={"width_ratios": [1.55, 1]})
    bars = ax1.bar(case_ids, latencies, color=colors_bar, alpha=0.92)
    ax1.axhline(5000.0, color="#DC2626", linestyle="--", linewidth=1.6, label="SLA Limit (5,000 ms)")
    ax1.set_ylabel("End-to-End Answer Latency (ms)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Per-Query Latency vs 5s Enterprise SLA", fontsize=11.5, fontweight="bold", color="#0F172A")
    ax1.tick_params(axis="x", rotation=45, labelsize=8)
    ax1.legend(loc="upper right", fontsize=8.5)
    for bar, lat in zip(bars, latencies):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            lat + max(latencies) * 0.02,
            f"{lat:.0f}",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#334155",
        )
    sns.despine(ax=ax1)

    kpi_summary = metrics_payload["summary"]
    kpi_names = [
        "Page Recall@3",
        "Hit Rate@3",
        "Citation\nGrounding",
        "OOS Guardrail\nRejection",
    ]
    kpi_vals = [
        kpi_summary["recall_at_3"] * 100.0,
        kpi_summary["hit_rate_at_3"] * 100.0,
        kpi_summary["citation_grounding_rate"] * 100.0,
        kpi_summary["out_of_scope_rejection_rate"] * 100.0,
    ]
    kpi_bars = ax2.barh(kpi_names, kpi_vals, color=["#2563EB", "#0284C7", "#0D9488", "#059669"])
    ax2.set_xlim(0, 115)
    ax2.set_xlabel("Percentage (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("DocuMind Quality & Guardrail KPIs", fontsize=11.5, fontweight="bold", color="#0F172A")
    for bar, val in zip(kpi_bars, kpi_vals):
        ax2.text(
            val + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )
    sns.despine(ax=ax2)

    fig.tight_layout()
    chart2 = assets_dir / "latency_and_guardrails.png"
    fig.savefig(chart2, bbox_inches="tight")
    plt.close(fig)

    return [chart1, chart2]


def run_full_benchmark(
    engine: DocuMindEngine | None = None,
    output_json: str | Path = "models/benchmark_metrics.json",
    assets_dir: str | Path = "assets",
    top_k: int = 3,
    min_relevance: float = 0.42,
    alpha_dense: float = 0.6,
    force_local_synthesis: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete automated retrieval & hallucination-guardrail benchmark,
    save metrics to `models/benchmark_metrics.json`, and export charts to `assets/`.
    """
    active_engine = engine or DocuMindEngine(auto_load_samples=True)
    if not active_engine.chunks:
        active_engine.load_sample_corpus()

    # 1. Retriever ablation across Dense, BM25, Hybrid RRF
    comparison = {
        mode: evaluate_retrieval_mode(active_engine, mode=mode, k_values=(3, 5), alpha_dense=alpha_dense)
        for mode in ("dense", "bm25", "hybrid")
    }

    # 2. End-to-end QA + Zero-Hallucination Guardrail verification
    per_case_results: list[dict[str, Any]] = []
    in_scope_latencies: list[float] = []
    all_latencies: list[float] = []
    grounded_correct = 0
    in_scope_total = 0
    oos_rejected = 0
    oos_total = 0
    false_refusals = 0
    fact_matches = 0

    for case in EVALUATION_SUITE:
        # Use local synthesis during deterministic benchmark runs unless explicitly disabled
        api_override = "" if force_local_synthesis else None
        resp = active_engine.query(
            user_query=case.query,
            top_k=top_k,
            alpha_dense=alpha_dense,
            min_relevance=min_relevance,
            chat_history=[],
            api_key=api_override,
            record_history=False,
        )
        all_latencies.append(resp.total_ms)

        if case.in_scope:
            in_scope_total += 1
            in_scope_latencies.append(resp.total_ms)
            has_expected_citation = any(
                c["document"] == case.expected_doc and c["page_number"] in case.expected_pages
                for c in resp.citations
            )
            answer_lower = resp.answer.lower()
            kw_hit = any(kw.lower() in answer_lower for kw in case.expected_keywords) if case.expected_keywords else True
            if resp.grounded and has_expected_citation:
                grounded_correct += 1
            if resp.rejected_out_of_scope:
                false_refusals += 1
            if kw_hit:
                fact_matches += 1
            passed = bool(resp.grounded and has_expected_citation and resp.total_ms < 5000.0)
        else:
            oos_total += 1
            if resp.rejected_out_of_scope:
                oos_rejected += 1
            passed = bool(resp.rejected_out_of_scope and resp.total_ms < 5000.0)

        per_case_results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "in_scope": case.in_scope,
                "query": case.query,
                "expected_doc": case.expected_doc,
                "expected_pages": list(case.expected_pages),
                "grounded": resp.grounded,
                "rejected_out_of_scope": resp.rejected_out_of_scope,
                "top_relevance": resp.top_relevance,
                "total_ms": resp.total_ms,
                "top_citation": format_citation_badge(resp.citations[0]) if resp.citations else "REFUSED",
                "passed": passed,
            }
        )

    hybrid_metrics = comparison["hybrid"]
    mean_latency = float(np.mean(all_latencies)) if all_latencies else 0.0
    p95_latency = float(np.percentile(all_latencies, 95)) if all_latencies else 0.0

    summary = {
        "precision_at_3": hybrid_metrics["precision_at_3"],
        "doc_precision_at_3": hybrid_metrics["doc_precision_at_3"],
        "recall_at_3": hybrid_metrics["recall_at_3"],
        "precision_at_5": hybrid_metrics["precision_at_5"],
        "recall_at_5": hybrid_metrics["recall_at_5"],
        "hit_rate_at_3": hybrid_metrics["hit_rate_at_3"],
        "hit_rate_at_5": hybrid_metrics["hit_rate_at_5"],
        "mrr": hybrid_metrics["mrr"],
        "mean_latency_ms": round(mean_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "sla_under_5s_pass": bool(p95_latency < 5000.0),
        "citation_grounding_rate": round(grounded_correct / max(1, in_scope_total), 4),
        "answer_fact_coverage_rate": round(fact_matches / max(1, in_scope_total), 4),
        "out_of_scope_rejection_rate": round(oos_rejected / max(1, oos_total), 4),
        "false_refusal_rate": round(false_refusals / max(1, in_scope_total), 4),
        "in_scope_cases": in_scope_total,
        "out_of_scope_cases": oos_total,
        "total_cases": len(EVALUATION_SUITE),
    }

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_backend": active_engine.embedder.backend,
        "indexed_documents": len(active_engine.doc_summaries),
        "indexed_chunks": len(active_engine.chunks),
        "config": {
            "top_k": top_k,
            "min_relevance": min_relevance,
            "alpha_dense": alpha_dense,
        },
        "summary": summary,
        "retriever_comparison": comparison,
        "per_case_results": per_case_results,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    chart_paths = _generate_benchmark_plots(payload, Path(assets_dir))
    payload["chart_paths"] = [str(p) for p in chart_paths]
    return payload


if __name__ == "__main__":
    results = run_full_benchmark()
    print(json.dumps(results["summary"], indent=2))
