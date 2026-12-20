"""
DocuMind Hybrid Retrieval & Grounded Synthesis Engine.

Combines dense semantic search (FAISS + BAAI/bge-small-en-v1.5 or all-MiniLM-L6-v2)
with sparse lexical keyword search (BM25Okapi) via Reciprocal Rank Fusion (RRF),
multi-turn conversational memory, strict zero-hallucination guardrail rejection,
and Google Gemini API synthesis with automatic extractive local fallback.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.data_loader import (
    DEFAULT_SAMPLE_DIR,
    DocumentChunk,
    generate_sample_pdfs,
    load_documents,
)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
SUPPORTED_GEMINI_MODELS = ("gemini-3.8-flash", "gemini-4-neon")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "may", "might", "must", "no", "not", "of", "on",
    "or", "our", "shall", "should", "such", "than", "that", "the", "their",
    "them", "there", "these", "they", "this", "those", "to", "under", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
}

_FOLLOWUP_TRIGGERS = {
    "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "thereof", "therein", "same", "above", "earlier", "previous",
}


def tokenize_legal(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize enterprise/legal text while keeping numbers, percentages, and codes."""
    tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*%?", text.lower())
    cleaned = [t.strip("._-") for t in tokens if len(t.strip("._-")) > 1 or t.isdigit()]
    if remove_stopwords:
        return [t for t in cleaned if t not in _STOPWORDS]
    return cleaned


def _content_terms(text: str) -> set[str]:
    return set(tokenize_legal(text, remove_stopwords=True))


def _keyword_overlap(query: str, text: str) -> float:
    q_terms = _content_terms(query)
    if not q_terms:
        return 0.0
    t_terms = _content_terms(text)
    if not t_terms:
        return 0.0

    matched = 0.0
    for qt in q_terms:
        if qt in t_terms:
            matched += 1.0
        elif len(qt) >= 5 and any(tt.startswith(qt[:5]) or qt.startswith(tt[:5]) for tt in t_terms if len(tt) >= 5):
            matched += 0.75
    return min(1.0, matched / len(q_terms))


class DenseEmbedder:
    """
    Dense embedding wrapper supporting HuggingFace SentenceTransformers
    (`BAAI/bge-small-en-v1.5` / `all-MiniLM-L6-v2`) with an automatic offline
    TF-IDF + TruncatedSVD dense fallback if hub weights cannot be loaded.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.backend = "uninitialized"
        self._st_model = None
        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._load_sentence_transformer()

    def _load_sentence_transformer(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._st_model = SentenceTransformer(self.model_name)
            self.backend = f"sentence-transformers:{self.model_name}"
        except Exception:
            self._st_model = None
            self.backend = "tfidf-svd-fallback"

    def fit_and_encode_corpus(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        if self._st_model is not None:
            vectors = self._st_model.encode(
                list(texts),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32)

        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=4096)
        tfidf_mat = self._tfidf.fit_transform(texts)
        n_components = max(2, min(128, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1))
        if n_components >= 2:
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            dense = self._svd.fit_transform(tfidf_mat)
        else:
            dense = tfidf_mat.toarray()
        dense = normalize(dense, norm="l2")
        return np.asarray(dense, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if self._st_model is not None:
            formatted = query
            if "bge" in self.model_name.lower():
                formatted = f"Represent this sentence for searching relevant passages: {query}"
            vec = self._st_model.encode(
                [formatted],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vec, dtype=np.float32)

        if self._tfidf is None:
            raise RuntimeError("Fallback embedder has not been fitted on corpus yet.")
        tfidf_q = self._tfidf.transform([query])
        dense_q = self._svd.transform(tfidf_q) if self._svd is not None else tfidf_q.toarray()
        dense_q = normalize(dense_q, norm="l2")
        return np.asarray(dense_q, dtype=np.float32)


@dataclass
class RetrievalHit:
    """Single retrieved chunk with multi-signal fusion scores."""

    chunk: DocumentChunk
    rrf_score: float
    dense_score: float
    bm25_score: float
    relevance_score: float
    dense_rank: int
    bm25_rank: int
    keyword_overlap: float


class HybridRetriever:
    """
    Hybrid FAISS + BM25Okapi retriever fused with Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        embedder: DenseEmbedder | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder or DenseEmbedder()
        self.faiss_index: faiss.IndexFlatIP | None = None
        self.bm25: BM25Okapi | None = None
        self.corpus_vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._build_indices()

    def _build_indices(self) -> None:
        if not self.chunks:
            return
        texts = [c.text for c in self.chunks]
        self.corpus_vectors = self.embedder.fit_and_encode_corpus(texts)
        dim = self.corpus_vectors.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.corpus_vectors)

        tokenized = [tokenize_legal(t) or t.lower().split() for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        alpha_dense: float = 0.6,
        rrf_k: int = 60,
        mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
    ) -> list[RetrievalHit]:
        if not self.chunks or self.faiss_index is None or self.bm25 is None:
            return []

        n_docs = len(self.chunks)
        k_out = min(max(1, top_k), n_docs)

        # 1. Dense semantic search via FAISS inner product (cosine on normalized vecs)
        q_vec = self.embedder.encode_query(query)
        raw_sims, raw_ids = self.faiss_index.search(q_vec, n_docs)
        dense_scores = np.zeros(n_docs, dtype=np.float32)
        dense_ranks: dict[int, int] = {}
        for rank_idx, (doc_idx, sim) in enumerate(zip(raw_ids[0], raw_sims[0]), start=1):
            if doc_idx >= 0:
                dense_scores[doc_idx] = float(max(0.0, min(1.0, sim)))
                dense_ranks[int(doc_idx)] = rank_idx

        # 2. Sparse lexical search via BM25Okapi
        q_tokens = tokenize_legal(query) or query.lower().split()
        bm25_raw = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)

        bm25_order = np.argsort(-bm25_raw)
        bm25_ranks = {int(doc_idx): rank_idx for rank_idx, doc_idx in enumerate(bm25_order, start=1)}

        # 3. Fusion scoring
        hits: list[RetrievalHit] = []
        max_possible_rrf = 1.0 / (rrf_k + 1)
        is_st_embedder = self.embedder.backend.startswith("sentence-transformers")

        for idx, chunk in enumerate(self.chunks):
            d_rank = dense_ranks.get(idx, n_docs)
            b_rank = bm25_ranks.get(idx, n_docs)
            d_score = float(dense_scores[idx])
            b_score_raw = float(bm25_raw[idx])
            # Saturating BM25 scaling avoids inflating weak matches to 1.0
            b_score_sat = b_score_raw / (b_score_raw + 6.0) if b_score_raw > 0 else 0.0
            kw_overlap = _keyword_overlap(query, chunk.text)

            # Calibrate dense cosine score (transformer embeddings have ~0.35 baseline floor)
            if is_st_embedder:
                d_cal = max(0.0, min(1.0, (d_score - 0.35) / 0.50))
            else:
                d_cal = d_score

            if mode == "dense":
                rrf_val = 1.0 / (rrf_k + d_rank)
                rel_score = d_cal
            elif mode == "bm25":
                rrf_val = 1.0 / (rrf_k + b_rank)
                rel_score = 0.65 * b_score_sat + 0.35 * kw_overlap
            else:
                # Zero-BM25-signal chunks shouldn't gain artificial sparse rank boost
                sparse_rrf = (1.0 / (rrf_k + b_rank)) if b_score_raw > 0 else 0.0
                dense_rrf = 1.0 / (rrf_k + d_rank)
                rrf_val = alpha_dense * dense_rrf + (1.0 - alpha_dense) * sparse_rrf
                rrf_norm = min(1.0, rrf_val / max_possible_rrf)

                # Weight RRF consensus by actual semantic/lexical evidence strength
                lexical_strength = 0.55 * b_score_sat + 0.45 * kw_overlap
                evidence_gate = max(d_cal, lexical_strength)
                rel_score = min(
                    1.0,
                    0.50 * d_cal + 0.25 * (rrf_norm * evidence_gate) + 0.25 * lexical_strength,
                )

            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    rrf_score=float(rrf_val),
                    dense_score=d_score,
                    bm25_score=b_score_raw,
                    relevance_score=round(float(rel_score), 4),
                    dense_rank=d_rank,
                    bm25_rank=b_rank,
                    keyword_overlap=round(float(kw_overlap), 4),
                )
            )

        if mode == "dense":
            hits.sort(key=lambda h: h.dense_score, reverse=True)
        elif mode == "bm25":
            hits.sort(key=lambda h: (h.bm25_score, h.keyword_overlap), reverse=True)
        else:
            hits.sort(key=lambda h: (h.rrf_score, h.dense_score), reverse=True)

        return hits[:k_out]


@dataclass
class QueryResponse:
    """Complete structured answer with citations, guardrails, and telemetry."""

    query: str
    effective_query: str
    answer: str
    grounded: bool
    rejected_out_of_scope: bool
    refusal_reason: str | None
    mode: str
    model_name: str
    citations: list[dict[str, Any]]
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    top_relevance: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split_sentences(text: str) -> list[str]:
    """Split chunk text into clean sentences while protecting decimal numbers."""
    normalized = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", normalized)
    return [p.strip() for p in parts if len(p.strip()) >= 20]


def _highlight_verbatim(snippet: str, query: str, max_len: int = 520) -> str:
    """Create HTML-highlighted verbatim snippet emphasizing query terms."""
    from html import escape

    terms = sorted(_content_terms(query), key=len, reverse=True)
    text = snippet.strip()
    if len(text) > max_len:
        # Center window around first matching term if possible
        lower = text.lower()
        first_pos = len(text)
        for term in terms:
            idx = lower.find(term)
            if 0 <= idx < first_pos:
                first_pos = idx
        start = max(0, first_pos - 120) if first_pos < len(text) else 0
        end = min(len(text), start + max_len)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(text) else ""
        text = prefix + text[start:end].strip() + suffix

    escaped = escape(text)
    if not terms:
        return escaped

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in terms[:12]) + r"[a-z0-9]*)\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub(r"<mark>\1</mark>", escaped)


class DocuMindEngine:
    """
    Stateful enterprise RAG orchestrator with hybrid retrieval, conversational
    memory, strict zero-hallucination guardrails, and Gemini/local synthesis.
    """

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        gemini_model: str | None = None,
        auto_load_samples: bool = True,
    ) -> None:
        self.embedding_model_name = embedding_model
        self.gemini_model_name = gemini_model or os.getenv("DOCUMIND_GEMINI_MODEL", "gemini-3.8-flash")
        self.embedder = DenseEmbedder(model_name=embedding_model)
        self.chunks: list[DocumentChunk] = []
        self.doc_summaries: list[dict[str, Any]] = []
        self.retriever: HybridRetriever | None = None
        self.chat_history: list[dict[str, Any]] = []

        if auto_load_samples:
            self.load_sample_corpus()

    def load_sample_corpus(self, sample_dir: str | Path = DEFAULT_SAMPLE_DIR) -> list[dict[str, Any]]:
        """Generate (if missing) and index the built-in enterprise sample PDFs."""
        generate_sample_pdfs(output_dir=sample_dir, force=False)
        chunks, summaries = load_documents(sample_dir)
        self.index_chunks(chunks, summaries)
        return summaries

    def index_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        doc_summaries: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Replace the active corpus index with the provided chunks."""
        self.chunks = list(chunks)
        self.doc_summaries = list(doc_summaries or [])
        self.retriever = HybridRetriever(self.chunks, embedder=self.embedder) if self.chunks else None

    def add_chunks(
        self,
        new_chunks: Sequence[DocumentChunk],
        new_summaries: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Append new documents (replacing any prior file with the same filename)."""
        incoming_names = {c.source for c in new_chunks}
        kept_chunks = [c for c in self.chunks if c.source not in incoming_names]
        kept_summaries = [s for s in self.doc_summaries if s.get("filename") not in incoming_names]

        combined_chunks = kept_chunks + list(new_chunks)
        combined_summaries = kept_summaries + list(new_summaries or [])
        self.index_chunks(combined_chunks, combined_summaries)

    def clear_history(self) -> None:
        self.chat_history = []

    def _resolve_api_key(self, api_key: str | None = None) -> str | None:
        if api_key and api_key.strip():
            return api_key.strip()
        env_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if env_key:
            return env_key
        try:
            import streamlit as st

            secret_key = st.secrets.get("GOOGLE_API_KEY", "")
            if isinstance(secret_key, str) and secret_key.strip():
                return secret_key.strip()
        except Exception:
            pass
        return None

    def _contextualize_query(
        self,
        query: str,
        history: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """
        Resolve multi-turn conversational references (e.g. 'What about the cure period?')
        using the preceding turn without polluting standalone queries.
        """
        hist = list(history if history is not None else self.chat_history)
        if not hist:
            return query

        tokens = set(re.findall(r"[a-z]+", query.lower()))
        is_short_followup = len(query.split()) <= 8 and bool(tokens & _FOLLOWUP_TRIGGERS or query.lower().startswith(("what about", "and ", "how long", "what is the")))
        if not is_short_followup:
            return query

        last_user = next((m["content"] for m in reversed(hist) if m.get("role") == "user"), "")
        if not last_user:
            return query
        prior_terms = [t for t in tokenize_legal(last_user) if t not in tokens][:5]
        if not prior_terms:
            return query
        return f"{query} (context: {' '.join(prior_terms)})"

    def _passes_grounding_guardrail(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        min_relevance: float,
    ) -> tuple[bool, str | None]:
        """
        Verify whether retrieved chunks provide sufficient evidence to answer
        without hallucinating. Returns `(is_grounded, refusal_reason)`.
        """
        if not hits:
            return False, "No documents are currently indexed in the knowledge base."

        top = hits[0]
        max_kw = max(h.keyword_overlap for h in hits[:3])
        max_dense = max(h.dense_score for h in hits[:3])
        max_bm25 = max(h.bm25_score for h in hits[:3])
        is_st_embedder = self.embedder.backend.startswith("sentence-transformers")

        if top.relevance_score < min_relevance:
            return (
                False,
                f"Top retrieval relevance ({top.relevance_score:.2f}) fell below the "
                f"zero-hallucination guardrail threshold ({min_relevance:.2f}).",
            )

        # Secondary semantic + lexical corroboration check for adversarial out-of-scope queries
        if is_st_embedder:
            if max_dense < 0.58 and max_kw < 0.35:
                return (
                    False,
                    "Query terms lack sufficient semantic similarity and lexical grounding "
                    "in the indexed enterprise documents.",
                )
        else:
            if max_dense < 0.35 and max_kw < 0.25:
                return (
                    False,
                    "Query terms lack sufficient semantic similarity and lexical grounding "
                    "in the indexed enterprise documents.",
                )

        if max_bm25 < 0.5 and max_kw < 0.15 and max_dense < 0.55:
            return (
                False,
                "No verbatim lexical match or strong semantic passage found in the corpus.",
            )

        return True, None

    def _synthesize_with_gemini(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        history: Sequence[dict[str, Any]],
        api_key: str,
        model_name: str,
    ) -> tuple[str, str]:
        """Call Google Gemini via langchain-google-genai with strict grounding instructions."""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        from langchain_google_genai import ChatGoogleGenerativeAI

        context_blocks = []
        for idx, hit in enumerate(hits, start=1):
            c = hit.chunk
            context_blocks.append(
                f"[{idx}] Document: {c.source} | Page {c.page_number} | Section: {c.section} | "
                f"Relevance: {hit.relevance_score:.2f}\n{c.text}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "You are DocuMind, an enterprise legal and compliance intelligence assistant.\n"
            "STRICT ZERO-HALLUCINATION RULES:\n"
            "1. Answer ONLY using facts explicitly stated in the provided Context Passages.\n"
            "2. Cite every factual statement inline using the exact format: "
            "[DocumentName | Page X].\n"
            "3. Never extrapolate, invent clauses, or use outside knowledge.\n"
            "4. If the Context Passages do not contain sufficient evidence to answer, "
            "respond ONLY with: INSUFFICIENT_EVIDENCE: The indexed documents do not "
            "contain verifiable information to answer this question."
        )

        messages: list[Any] = [SystemMessage(content=system_prompt)]
        for turn in history[-4:]:
            role = turn.get("role")
            content = str(turn.get("content", ""))
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        user_prompt = (
            f"Context Passages:\n{context_str}\n\n"
            f"User Question: {query}\n\n"
            "Provide a concise, executive-ready grounded answer with inline [Document | Page X] citations:"
        )
        messages.append(HumanMessage(content=user_prompt))

        candidate_models = [model_name] + [m for m in SUPPORTED_GEMINI_MODELS if m != model_name]
        last_err: Exception | None = None
        for candidate in candidate_models:
            try:
                llm = ChatGoogleGenerativeAI(
                    model=candidate,
                    google_api_key=api_key,
                    temperature=0.0,
                    max_output_tokens=700,
                )
                resp = llm.invoke(messages)
                content = resp.content if isinstance(resp.content, str) else str(resp.content)
                return content.strip(), candidate
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Gemini invocation failed: {last_err}")

    def _synthesize_extractive(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        max_sentences: int = 4,
    ) -> str:
        """
        Deterministic, zero-hallucination local extractive synthesis fallback.
        Selects and formats the highest-relevance verbatim sentences with citations.
        """
        q_terms = _content_terms(query)
        scored_sentences: list[tuple[float, str, RetrievalHit]] = []

        for rank_idx, hit in enumerate(hits):
            sentences = _split_sentences(hit.chunk.text)
            if not sentences:
                sentences = [hit.chunk.text.strip()]
            for sent in sentences:
                s_terms = _content_terms(sent)
                overlap = _keyword_overlap(query, sent)
                has_numbers = 0.08 if re.search(r"\d", sent) else 0.0
                rank_bonus = max(0.0, 0.25 - 0.05 * rank_idx)
                score = (
                    0.50 * overlap
                    + 0.35 * hit.relevance_score
                    + rank_bonus
                    + has_numbers
                )
                if q_terms and not (q_terms & s_terms) and overlap == 0:
                    score *= 0.65
                scored_sentences.append((score, sent, hit))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, RetrievalHit]] = []
        seen_term_sets: list[set[str]] = []
        for _, sent, hit in scored_sentences:
            s_terms = _content_terms(sent)
            # Deduplicate near-identical sentences across overlapping chunks
            is_duplicate = False
            for prev_terms in seen_term_sets:
                union = prev_terms | s_terms
                if union and (len(prev_terms & s_terms) / len(union)) > 0.72:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue
            selected.append((sent, hit))
            seen_term_sets.append(s_terms)
            if len(selected) >= max_sentences:
                break

        if not selected:
            top = hits[0]
            return (
                f"{top.chunk.text[:350].strip()} "
                f"[{top.chunk.source} | Page {top.chunk.page_number}]"
            )

        lines = []
        for sent, hit in selected:
            clean_sent = sent.rstrip()
            if not clean_sent.endswith((".", "!", "?")):
                clean_sent += "."
            lines.append(f"- {clean_sent} **[{hit.chunk.source} | Page {hit.chunk.page_number}]**")

        header = "**Verified Findings (Extractive Grounded Synthesis):**\n"
        return header + "\n".join(lines)

    def _build_citations(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
    ) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        for hit in hits:
            c = hit.chunk
            citations.append(
                {
                    "document": c.source,
                    "page_number": c.page_number,
                    "total_pages": c.total_pages,
                    "section": c.section,
                    "chunk_id": c.chunk_id,
                    "relevance_score": hit.relevance_score,
                    "dense_score": round(hit.dense_score, 4),
                    "bm25_score": round(hit.bm25_score, 4),
                    "rrf_score": round(hit.rrf_score, 6),
                    "keyword_overlap": hit.keyword_overlap,
                    "snippet": c.text,
                    "highlighted_snippet": _highlight_verbatim(c.text, query),
                    "citation_tag": f"[{c.source} | Page {c.page_number} | Score {hit.relevance_score:.2f}]",
                }
            )
        return citations

    def query(
        self,
        user_query: str,
        top_k: int = 4,
        alpha_dense: float = 0.6,
        min_relevance: float = 0.42,
        chat_history: Sequence[dict[str, Any]] | None = None,
        gemini_model: str | None = None,
        api_key: str | None = None,
        record_history: bool = True,
    ) -> QueryResponse:
        """
        Execute end-to-end hybrid retrieval, guardrail checking, grounded synthesis,
        and verifiable citation formatting.
        """
        t_start = time.perf_counter()
        active_history = list(chat_history if chat_history is not None else self.chat_history)
        effective_query = self._contextualize_query(user_query, active_history)

        t_ret_start = time.perf_counter()
        hits = (
            self.retriever.retrieve(
                query=effective_query,
                top_k=top_k,
                alpha_dense=alpha_dense,
                mode="hybrid",
            )
            if self.retriever is not None
            else []
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        is_grounded, refusal_reason = self._passes_grounding_guardrail(
            effective_query, hits, min_relevance=min_relevance
        )

        t_gen_start = time.perf_counter()
        top_rel = hits[0].relevance_score if hits else 0.0
        resolved_key = self._resolve_api_key(api_key)
        target_model = gemini_model or self.gemini_model_name

        if not is_grounded:
            answer = (
                "🛡️ **Zero-Hallucination Guardrail Triggered — Out-of-Scope / Unverified Query**\n\n"
                "I cannot answer this request because the indexed documents do not contain "
                "verifiable evidence supporting it. "
                f"({refusal_reason})"
            )
            citations: list[dict[str, Any]] = []
            mode = "guardrail_refusal"
            used_model = "guardrail-v1"
            rejected = True
        else:
            citations = self._build_citations(effective_query, hits)
            rejected = False
            if resolved_key:
                try:
                    answer, used_model = self._synthesize_with_gemini(
                        query=user_query,
                        hits=hits,
                        history=active_history,
                        api_key=resolved_key,
                        model_name=target_model,
                    )
                    mode = "gemini_api"
                    if answer.startswith("INSUFFICIENT_EVIDENCE"):
                        is_grounded = False
                        rejected = True
                        refusal_reason = "LLM abstained due to insufficient context evidence."
                        citations = []
                except Exception as exc:
                    answer = self._synthesize_extractive(effective_query, hits)
                    mode = "extractive_fallback"
                    used_model = f"extractive-local (gemini fallback: {type(exc).__name__})"
            else:
                answer = self._synthesize_extractive(effective_query, hits)
                mode = "extractive_fallback"
                used_model = "extractive-local-synthesizer"

        generation_ms = (time.perf_counter() - t_gen_start) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        if record_history:
            self.chat_history.append({"role": "user", "content": user_query})
            self.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                    "grounded": is_grounded,
                }
            )

        return QueryResponse(
            query=user_query,
            effective_query=effective_query,
            answer=answer,
            grounded=is_grounded,
            rejected_out_of_scope=rejected,
            refusal_reason=refusal_reason,
            mode=mode,
            model_name=used_model,
            citations=citations,
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
            top_relevance=round(top_rel, 4),
            metadata={
                "embedding_backend": self.embedder.backend,
                "indexed_chunks": len(self.chunks),
                "indexed_docs": len(self.doc_summaries),
            },
        )

    def get_corpus_stats(self) -> dict[str, Any]:
        return {
            "documents": len(self.doc_summaries),
            "chunks": len(self.chunks),
            "embedding_backend": self.embedder.backend,
            "gemini_configured": bool(self._resolve_api_key()),
            "gemini_model": self.gemini_model_name,
            "doc_summaries": self.doc_summaries,
        }
