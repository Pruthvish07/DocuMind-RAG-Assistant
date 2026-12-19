"""
DocuMind — Enterprise Legal & Knowledge Command Center (Streamlit UI).

Features:
- Enterprise Light Mode (default) with dynamic Dark Mode sidebar toggle
- 1-click pre-loaded enterprise sample contracts + multi-PDF/TXT/MD upload
- Multi-turn conversational Q&A with concise, non-truncated citation pills
- Theme-aware verifiable source attribution cards with highlighted snippets
- Live system telemetry (latency, indexed chunks, CPU/RAM footprint)
- Retrieval Quality & Zero-Hallucination Guardrail Benchmark dashboard
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import streamlit as st

from src.data_loader import (
    DEFAULT_SAMPLE_DIR,
    generate_sample_pdfs,
    ingest_uploaded_files,
    load_documents,
)
from src.explain import run_full_benchmark
from src.model import SUPPORTED_GEMINI_MODELS, DocuMindEngine

# ---------------------------------------------------------------------------
# Page Configuration & Dynamic Theme CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="DocuMind | Enterprise Document Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

_KNOWN_SHORT_LABELS = {
    "enterprise_master_services_agreement": "MSA",
    "ai_governance_compliance_policy": "AI Policy",
    "enterprise_information_security_addendum": "Security",
}


def _build_theme_css(dark_mode: bool) -> str:
    """Return dynamic, theme-aware CSS variables and component overrides."""
    if dark_mode:
        palette = {
            "bg": "#0B1120",
            "sidebar_bg": "#111827",
            "card_bg": "#1E293B",
            "surface_subtle": "#172033",
            "border": "#334155",
            "text_primary": "#F8FAFC",
            "text_muted": "#94A3B8",
            "accent": "#6366F1",
            "accent_hover": "#4F46E5",
            "accent_soft": "rgba(99, 102, 241, 0.16)",
            "accent_text": "#C7D2FE",
            "accent_border": "rgba(99, 102, 241, 0.45)",
            "tag_bg": "#312E81",
            "tag_text": "#E0E7FF",
            "cit_bg": "#1E293B",
            "cit_inner_bg": "#0F172A",
            "cit_border": "#6366F1",
            "cit_header": "#E0E7FF",
            "mark_bg": "#854D0E",
            "mark_text": "#FEF9C3",
            "badge_bg": "#1E293B",
            "badge_text": "#CBD5E1",
            "badge_dot": "#10B981",
            "shadow": "0 1px 3px rgba(0, 0, 0, 0.35), 0 1px 2px rgba(0, 0, 0, 0.25)",
            "banner_grad": "linear-gradient(135deg, #111827 0%, #1E1B4B 60%, #1E3A8A 100%)",
            "banner_border": "#334155",
            "banner_title": "#F8FAFC",
            "banner_sub": "#CBD5E1",
            "telemetry_bg": "#0F172A",
            "telemetry_border": "#334155",
            "code_bg": "#0F172A",
            "code_text": "#93C5FD",
        }
    else:
        palette = {
            "bg": "#F8FAFC",
            "sidebar_bg": "#FFFFFF",
            "card_bg": "#FFFFFF",
            "surface_subtle": "#F1F5F9",
            "border": "#E2E8F0",
            "text_primary": "#0F172A",
            "text_muted": "#475569",
            "accent": "#1E3A8A",
            "accent_hover": "#1D4ED8",
            "accent_soft": "#EFF6FF",
            "accent_text": "#1E3A8A",
            "accent_border": "#BFDBFE",
            "tag_bg": "#1E3A8A",
            "tag_text": "#FFFFFF",
            "cit_bg": "#EFF6FF",
            "cit_inner_bg": "#FFFFFF",
            "cit_border": "#1E3A8A",
            "cit_header": "#1E3A8A",
            "mark_bg": "#FEF08A",
            "mark_text": "#0F172A",
            "badge_bg": "#F1F5F9",
            "badge_text": "#334155",
            "badge_dot": "#059669",
            "shadow": "0 1px 3px rgba(0, 0, 0, 0.06)",
            "banner_grad": "linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 55%, #EFF6FF 100%)",
            "banner_border": "#E2E8F0",
            "banner_title": "#0F172A",
            "banner_sub": "#475569",
            "telemetry_bg": "#F8FAFC",
            "telemetry_border": "#E2E8F0",
            "code_bg": "#F1F5F9",
            "code_text": "#1E3A8A",
        }

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {{
        --dm-bg: {palette['bg']};
        --dm-sidebar-bg: {palette['sidebar_bg']};
        --dm-card-bg: {palette['card_bg']};
        --dm-surface-subtle: {palette['surface_subtle']};
        --dm-border: {palette['border']};
        --dm-text: {palette['text_primary']};
        --dm-muted: {palette['text_muted']};
        --dm-accent: {palette['accent']};
        --dm-accent-hover: {palette['accent_hover']};
        --dm-accent-soft: {palette['accent_soft']};
        --dm-accent-text: {palette['accent_text']};
        --dm-accent-border: {palette['accent_border']};
        --dm-tag-bg: {palette['tag_bg']};
        --dm-tag-text: {palette['tag_text']};
        --dm-cit-bg: {palette['cit_bg']};
        --dm-cit-inner: {palette['cit_inner_bg']};
        --dm-cit-border: {palette['cit_border']};
        --dm-cit-header: {palette['cit_header']};
        --dm-mark-bg: {palette['mark_bg']};
        --dm-mark-text: {palette['mark_text']};
        --dm-badge-bg: {palette['badge_bg']};
        --dm-badge-text: {palette['badge_text']};
        --dm-badge-dot: {palette['badge_dot']};
        --dm-shadow: {palette['shadow']};
        --dm-banner-grad: {palette['banner_grad']};
        --dm-banner-border: {palette['banner_border']};
        --dm-banner-title: {palette['banner_title']};
        --dm-banner-sub: {palette['banner_sub']};
        --dm-telemetry-bg: {palette['telemetry_bg']};
        --dm-telemetry-border: {palette['telemetry_border']};
        --dm-code-bg: {palette['code_bg']};
        --dm-code-text: {palette['code_text']};
    }}

    /* Global App Surface & Typography (preserve icon font spans) */
    html, body, .stApp {{
        background-color: var(--dm-bg) !important;
        color: var(--dm-text) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }}

    .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp [data-testid="stMarkdownContainer"], .stApp input, .stApp textarea {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--dm-text);
    }}

    header[data-testid="stHeader"] {{
        background-color: var(--dm-bg) !important;
        border-bottom: 1px solid transparent;
    }}

    .block-container {{
        padding-top: 2.25rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1320px;
    }}

    /* Sidebar Surface & Border */
    section[data-testid="stSidebar"] {{
        background-color: var(--dm-sidebar-bg) !important;
        border-right: 1px solid var(--dm-border) !important;
    }}

    section[data-testid="stSidebar"] > div {{
        background-color: var(--dm-sidebar-bg) !important;
        padding-top: 1.25rem !important;
    }}

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: var(--dm-text) !important;
        letter-spacing: -0.015em;
    }}

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] small {{
        color: var(--dm-muted) !important;
    }}

    section[data-testid="stSidebar"] hr {{
        border-color: var(--dm-border) !important;
    }}

    /* Top Brand Banner */
    .documind-banner {{
        background: var(--dm-banner-grad);
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        border: 1px solid var(--dm-banner-border);
        box-shadow: var(--dm-shadow);
        margin-bottom: 0.7rem;
    }}
    .documind-banner-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
    }}
    .documind-banner h1 {{
        margin: 0 !important;
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em;
        color: var(--dm-banner-title) !important;
        line-height: 1.25 !important;
    }}
    .documind-banner p {{
        margin: 0.25rem 0 0 0 !important;
        color: var(--dm-banner-sub) !important;
        font-size: 0.88rem !important;
        font-weight: 400;
    }}

    /* Slim Top Status Bar & Pill Badges */
    .dm-status-bar {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        background-color: var(--dm-card-bg);
        border: 1px solid var(--dm-border);
        border-radius: 10px;
        padding: 0.5rem 0.85rem;
        margin-bottom: 0.9rem;
        box-shadow: var(--dm-shadow);
    }}
    .dm-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.22rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: var(--dm-badge-bg);
        color: var(--dm-badge-text);
        border: 1px solid var(--dm-border);
        line-height: 1.3;
        white-space: nowrap;
    }}
    .dm-pill-accent {{
        background-color: var(--dm-accent-soft);
        color: var(--dm-accent-text);
        border: 1px solid var(--dm-accent-border);
    }}
    .dm-dot {{
        width: 7px;
        height: 7px;
        border-radius: 9999px;
        background-color: var(--dm-badge-dot);
        display: inline-block;
    }}

    /* KPI Metric Cards */
    [data-testid="stMetric"] {{
        background-color: var(--dm-card-bg) !important;
        border: 1px solid var(--dm-border) !important;
        border-radius: 12px !important;
        padding: 0.85rem 1rem !important;
        box-shadow: var(--dm-shadow) !important;
    }}
    [data-testid="stMetricLabel"] p {{
        color: var(--dm-muted) !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--dm-text) !important;
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }}
    [data-testid="stMetricDelta"] {{
        color: var(--dm-accent-text) !important;
        font-size: 0.76rem !important;
    }}

    /* Buttons (Primary + Secondary, no default Streamlit red!) */
    .stButton > button {{
        border-radius: 8px !important;
        font-weight: 500 !important;
        font-size: 0.82rem !important;
        border: 1px solid var(--dm-border) !important;
        background-color: var(--dm-card-bg) !important;
        color: var(--dm-text) !important;
        box-shadow: var(--dm-shadow) !important;
        transition: all 0.15s ease !important;
        padding: 0.42rem 0.75rem !important;
    }}
    .stButton > button:hover {{
        border-color: var(--dm-accent) !important;
        color: var(--dm-accent-text) !important;
        background-color: var(--dm-accent-soft) !important;
    }}
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="baseButton-primary"] {{
        background-color: var(--dm-accent) !important;
        border-color: var(--dm-accent) !important;
        color: #FFFFFF !important;
    }}
    .stButton > button[kind="primary"] p,
    .stButton > button[data-testid="baseButton-primary"] p {{
        color: #FFFFFF !important;
    }}
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="baseButton-primary"]:hover {{
        background-color: var(--dm-accent-hover) !important;
        border-color: var(--dm-accent-hover) !important;
        color: #FFFFFF !important;
    }}

    /* Multiselect Tags / Pills (Override Streamlit default red!) */
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] {{
        background-color: var(--dm-tag-bg) !important;
        color: var(--dm-tag-text) !important;
        border-radius: 6px !important;
        border: 1px solid var(--dm-accent-border) !important;
        font-size: 0.75rem !important;
        font-weight: 500 !important;
    }}
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] span,
    [data-testid="stMultiSelect"] span[data-baseweb="tag"] svg {{
        color: var(--dm-tag-text) !important;
        fill: var(--dm-tag-text) !important;
    }}
    [data-baseweb="select"] > div {{
        background-color: var(--dm-card-bg) !important;
        border-color: var(--dm-border) !important;
        color: var(--dm-text) !important;
        border-radius: 8px !important;
    }}
    [data-baseweb="select"] * {{
        color: var(--dm-text) !important;
    }}

    /* Inputs, Textareas, File Uploader & Chat Input */
    [data-testid="stTextInput"] input,
    [data-testid="stChatInput"] textarea {{
        background-color: var(--dm-card-bg) !important;
        color: var(--dm-text) !important;
        border-color: var(--dm-border) !important;
        border-radius: 8px !important;
    }}
    [data-testid="stChatInput"] {{
        background-color: var(--dm-bg) !important;
    }}
    [data-testid="stFileUploader"] section {{
        background-color: var(--dm-surface-subtle) !important;
        border: 1px dashed var(--dm-border) !important;
        border-radius: 10px !important;
    }}
    [data-testid="stFileUploader"] section * {{
        color: var(--dm-text) !important;
    }}
    [data-testid="stFileUploader"] button {{
        background-color: var(--dm-card-bg) !important;
        border: 1px solid var(--dm-border) !important;
        color: var(--dm-text) !important;
    }}

    /* Slider & Toggle Accent */
    [data-testid="stSlider"] [role="slider"] {{
        background-color: var(--dm-accent) !important;
        border-color: var(--dm-accent) !important;
    }}
    [data-testid="stToggle"] [data-checked="true"] > div,
    [data-testid="stCheckbox"] [data-checked="true"] {{
        background-color: var(--dm-accent) !important;
        border-color: var(--dm-accent) !important;
    }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.25rem;
        border-bottom: 1px solid var(--dm-border);
        margin-bottom: 0.75rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        color: var(--dm-muted) !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 0.55rem 0.9rem !important;
        border-radius: 8px 8px 0 0 !important;
        background-color: transparent !important;
    }}
    .stTabs [aria-selected="true"] {{
        color: var(--dm-accent-text) !important;
        font-weight: 600 !important;
        background-color: var(--dm-accent-soft) !important;
        border-bottom: 2px solid var(--dm-accent) !important;
    }}

    /* Chat Messages */
    [data-testid="stChatMessage"] {{
        background-color: var(--dm-card-bg) !important;
        border: 1px solid var(--dm-border) !important;
        border-radius: 12px !important;
        padding: 1rem 1.15rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: var(--dm-shadow) !important;
    }}

    /* Expanders */
    [data-testid="stExpander"] {{
        background-color: var(--dm-card-bg) !important;
        border: 1px solid var(--dm-border) !important;
        border-radius: 10px !important;
        box-shadow: var(--dm-shadow) !important;
    }}
    [data-testid="stExpander"] summary {{
        color: var(--dm-text) !important;
    }}

    /* Alerts & Captions */
    [data-testid="stAlert"] {{
        border-radius: 10px !important;
        border: 1px solid var(--dm-border) !important;
        background-color: var(--dm-accent-soft) !important;
        color: var(--dm-text) !important;
    }}
    [data-testid="stCaptionContainer"] {{
        color: var(--dm-muted) !important;
    }}

    /* Theme-Aware Verifiable Citation Cards */
    .citation-card {{
        background-color: var(--dm-cit-bg);
        border: 1px solid var(--dm-border);
        border-left: 4px solid var(--dm-cit-border);
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin: 0.45rem 0 0.75rem 0;
        color: var(--dm-text);
        box-shadow: var(--dm-shadow);
    }}
    .citation-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
        font-weight: 700;
        font-size: 0.88rem;
        color: var(--dm-cit-header);
        margin-bottom: 0.35rem;
    }}
    .citation-meta {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
        font-size: 0.77rem;
        color: var(--dm-muted);
        margin-bottom: 0.55rem;
    }}
    .citation-metric-pill {{
        display: inline-block;
        background-color: var(--dm-code-bg);
        color: var(--dm-code-text);
        border: 1px solid var(--dm-border);
        border-radius: 6px;
        padding: 0.1rem 0.45rem;
        font-size: 0.73rem;
        font-weight: 600;
    }}
    .citation-snippet {{
        font-size: 0.88rem;
        line-height: 1.55;
        color: var(--dm-text);
        background: var(--dm-cit-inner);
        padding: 0.7rem 0.85rem;
        border-radius: 8px;
        border: 1px solid var(--dm-border);
    }}
    .citation-snippet mark {{
        background-color: var(--dm-mark-bg);
        color: var(--dm-mark-text);
        padding: 0.06rem 0.25rem;
        border-radius: 4px;
        font-weight: 600;
    }}

    /* Inline Answer Meta Pill Row */
    .answer-meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin: 0.55rem 0 0.7rem 0;
    }}

    /* Sidebar Telemetry Card */
    .telemetry-box {{
        background: var(--dm-telemetry-bg);
        color: var(--dm-text);
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
        font-size: 0.8rem;
        line-height: 1.55;
        border: 1px solid var(--dm-telemetry-border);
        box-shadow: var(--dm-shadow);
    }}
    .telemetry-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        padding: 0.18rem 0;
        border-bottom: 1px solid var(--dm-border);
    }}
    .telemetry-row:last-child {{
        border-bottom: none;
    }}
    .telemetry-key {{
        color: var(--dm-muted);
        font-weight: 500;
    }}
    .telemetry-val {{
        color: var(--dm-text);
        font-weight: 600;
        text-align: right;
    }}

    /* DataFrames */
    [data-testid="stDataFrame"] {{
        border: 1px solid var(--dm-border) !important;
        border-radius: 10px !important;
        overflow: hidden;
        box-shadow: var(--dm-shadow) !important;
    }}
    </style>
    """


def _short_doc_label(filename: str, fallback_index: int | None = None) -> str:
    """Create a concise, human-readable label for citation buttons."""
    stem = Path(filename).stem.lower()
    if stem in _KNOWN_SHORT_LABELS:
        return _KNOWN_SHORT_LABELS[stem]
    cleaned = re.sub(r"[_\-]+", " ", Path(filename).stem).strip()
    if not cleaned:
        return f"Doc {fallback_index}" if fallback_index is not None else "Doc"
    words = cleaned.split()
    if len(words) == 1:
        return words[0][:10]
    candidate = " ".join(words[:2])
    return candidate if len(candidate) <= 12 else words[0][:10]


def _format_citation_button_label(cit: dict[str, Any], index: int) -> str:
    """Format concise citation button text like `MSA · p.1 (0.72)`."""
    short_name = _short_doc_label(cit.get("document", ""), fallback_index=index + 1)
    page = cit.get("page_number", "?")
    score = cit.get("relevance_score", 0.0)
    return f"{short_name} · p.{page} ({score:.2f})"


# ---------------------------------------------------------------------------
# Cached Initialization & Session State
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Initializing DocuMind Hybrid FAISS + BM25 Engine...")
def get_shared_engine() -> DocuMindEngine:
    generate_sample_pdfs(DEFAULT_SAMPLE_DIR, force=False)
    return DocuMindEngine(auto_load_samples=True)


def _init_session_state() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_latency_ms" not in st.session_state:
        st.session_state.last_latency_ms = 0.0
    if "last_mode" not in st.session_state:
        st.session_state.last_mode = "ready"
    if "active_citation_selection" not in st.session_state:
        st.session_state.active_citation_selection = {}
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _get_process_telemetry() -> tuple[float, float]:
    proc = psutil.Process(os.getpid())
    ram_mb = proc.memory_info().rss / (1024 * 1024)
    cpu_pct = psutil.cpu_percent(interval=None)
    return round(cpu_pct, 1), round(ram_mb, 1)


def _detect_secret_api_key() -> str:
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = st.secrets.get("GOOGLE_API_KEY", "")
        if isinstance(secret_key, str):
            return secret_key.strip()
    except Exception:
        pass
    return ""


def _render_citation_card(cit: dict[str, Any]) -> None:
    doc_name = html.escape(str(cit.get("document", "Unknown")))
    page_num = html.escape(str(cit.get("page_number", "?")))
    total_pages = html.escape(str(cit.get("total_pages", "?")))
    section = html.escape(str(cit.get("section", "General")))
    rel_score = cit.get("relevance_score", 0.0)
    dense_score = cit.get("dense_score", 0.0)
    bm25_score = cit.get("bm25_score", 0.0)
    rrf_score = cit.get("rrf_score", 0.0)
    highlighted = cit.get("highlighted_snippet", "")

    st.markdown(
        f"""
        <div class="citation-card">
            <div class="citation-header">
                <span>📄 {doc_name} &nbsp;·&nbsp; Page {page_num} of {total_pages}</span>
                <span class="citation-metric-pill">Relevance {rel_score:.2f}</span>
            </div>
            <div class="citation-meta">
                <span>Section: <b>{section}</b></span>
                <span class="citation-metric-pill">Dense {dense_score:.3f}</span>
                <span class="citation-metric-pill">BM25 {bm25_score:.2f}</span>
                <span class="citation-metric-pill">RRF {rrf_score:.4f}</span>
            </div>
            <div class="citation-snippet">{highlighted}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _handle_user_query(
    engine: DocuMindEngine,
    prompt: str,
    top_k: int,
    alpha_dense: float,
    min_relevance: float,
    gemini_model: str,
    session_api_key: str,
) -> None:
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})

    effective_key = session_api_key.strip() or _detect_secret_api_key()
    resp = engine.query(
        user_query=prompt,
        top_k=top_k,
        alpha_dense=alpha_dense,
        min_relevance=min_relevance,
        chat_history=history_payload,
        gemini_model=gemini_model,
        api_key=effective_key,
        record_history=False,
    )

    st.session_state.last_latency_ms = resp.total_ms
    st.session_state.last_mode = resp.mode
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": resp.answer,
            "citations": resp.citations,
            "grounded": resp.grounded,
            "rejected_out_of_scope": resp.rejected_out_of_scope,
            "mode": resp.mode,
            "model_name": resp.model_name,
            "retrieval_ms": resp.retrieval_ms,
            "generation_ms": resp.generation_ms,
            "total_ms": resp.total_ms,
            "top_relevance": resp.top_relevance,
            "effective_query": resp.effective_query,
        }
    )


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

_init_session_state()

# --- Sidebar: Theme Toggle, Ingestion, Controls & Live Telemetry ---
with st.sidebar:
    st.markdown("### 🛡️ DocuMind Controls")
    st.caption("Enterprise Document Intelligence")
    dark_mode = st.toggle("Dark Mode", key="dark_mode")

    st.divider()

# Inject dynamic theme CSS right after reading the toggle state
st.markdown(_build_theme_css(dark_mode), unsafe_allow_html=True)

engine = get_shared_engine()

with st.sidebar:
    st.subheader("1. Pre-Loaded Sample Contracts")
    sample_files = sorted(DEFAULT_SAMPLE_DIR.glob("*.pdf"))
    sample_names = [p.name for p in sample_files]
    selected_samples = st.multiselect(
        "Select sample enterprise PDFs",
        options=sample_names,
        default=sample_names,
        help="Auto-generated realistic legal & AI governance PDFs ready out of the box.",
    )
    if st.button("📥 Load Selected Samples", use_container_width=True):
        if not selected_samples:
            st.warning("Select at least one sample contract.")
        else:
            t0 = time.perf_counter()
            chosen_paths = [DEFAULT_SAMPLE_DIR / name for name in selected_samples]
            chunks, summaries = load_documents(chosen_paths)
            engine.index_chunks(chunks, summaries)
            st.session_state.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            st.success(f"Indexed {len(summaries)} sample docs ({len(chunks)} chunks).")

    st.subheader("2. Upload Custom Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or Markdown files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    replace_corpus = st.checkbox("Replace current index with uploaded files", value=False)
    if st.button("⚡ Index Uploaded Files", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.warning("Please upload one or more PDF/TXT/MD files first.")
        else:
            t0 = time.perf_counter()
            payloads = [(f.name, f.getvalue()) for f in uploaded_files]
            new_chunks, new_summaries = ingest_uploaded_files(payloads)
            if replace_corpus:
                engine.index_chunks(new_chunks, new_summaries)
            else:
                engine.add_chunks(new_chunks, new_summaries)
            st.session_state.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            st.success(f"Indexed {len(new_summaries)} file(s) ({len(new_chunks)} chunks).")

    st.divider()
    st.subheader("3. Retrieval & Guardrail Tuning")
    top_k = st.slider("Top-K Evidence Chunks", min_value=1, max_value=8, value=4, step=1)
    alpha_dense = st.slider(
        "Dense vs BM25 Fusion Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        help="1.0 = pure FAISS semantic search, 0.0 = pure BM25 lexical search.",
    )
    min_relevance = st.slider(
        "Zero-Hallucination Confidence Threshold",
        min_value=0.20,
        max_value=0.75,
        value=0.42,
        step=0.02,
        help="Queries scoring below this threshold are blocked to prevent hallucinations.",
    )

    st.subheader("4. LLM Synthesis Engine")
    gemini_model = st.selectbox("Google Gemini Model", options=list(SUPPORTED_GEMINI_MODELS), index=0)
    session_api_key = st.text_input(
        "GOOGLE_API_KEY (Optional)",
        type="password",
        placeholder="Leave blank for local extractive mode",
        help="Automatically uses env/Streamlit secrets if configured; otherwise runs local zero-hallucination synthesis.",
    )
    has_key = bool(session_api_key.strip() or _detect_secret_api_key())
    mode_short = f"Gemini · {gemini_model}" if has_key else "Local Extractive"
    embed_short = stats_embed = engine.get_corpus_stats()["embedding_backend"]
    if ":" in stats_embed:
        embed_short = stats_embed.split(":", 1)[1]

    st.divider()
    st.subheader("5. Live System Telemetry")
    cpu_pct, ram_mb = _get_process_telemetry()
    stats = engine.get_corpus_stats()
    st.markdown(
        f"""
        <div class="telemetry-box">
            <div class="telemetry-row">
                <span class="telemetry-key">Synthesis</span>
                <span class="telemetry-val">{html.escape(mode_short)}</span>
            </div>
            <div class="telemetry-row">
                <span class="telemetry-key">Embedder</span>
                <span class="telemetry-val">{html.escape(embed_short)}</span>
            </div>
            <div class="telemetry-row">
                <span class="telemetry-key">Corpus</span>
                <span class="telemetry-val">{stats['documents']} docs · {stats['chunks']} chunks</span>
            </div>
            <div class="telemetry-row">
                <span class="telemetry-key">Last Latency</span>
                <span class="telemetry-val">{st.session_state.last_latency_ms:.1f} ms</span>
            </div>
            <div class="telemetry-row">
                <span class="telemetry-key">Host Usage</span>
                <span class="telemetry-val">CPU {cpu_pct}% · {ram_mb} MB</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Main Header Banner & Slim Top Status Bar ---
st.markdown(
    """
    <div class="documind-banner">
        <div class="documind-banner-row">
            <div>
                <h1>🛡️ DocuMind — Enterprise Legal & Knowledge Command Center</h1>
                <p>Verifiable contract analysis, policy intelligence, and zero-hallucination evidence attribution.</p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

engine_pill = f"Gemini API · {html.escape(gemini_model)}" if has_key else "Local Extractive Fallback"
theme_label = "Dark Mode" if dark_mode else "Light Mode"
st.markdown(
    f"""
    <div class="dm-status-bar">
        <span class="dm-pill"><span class="dm-dot"></span> Corpus: {stats['documents']} Docs · {stats['chunks']} Chunks</span>
        <span class="dm-pill dm-pill-accent">Retrieval: Hybrid RRF (FAISS + BM25)</span>
        <span class="dm-pill">Engine: {engine_pill}</span>
        <span class="dm-pill">Embedder: {html.escape(embed_short)}</span>
        <span class="dm-pill" style="margin-left:auto;">Theme: {theme_label}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Summary Strip
kcol1, kcol2, kcol3, kcol4 = st.columns(4)
kcol1.metric("Indexed Documents", value=stats["documents"])
kcol2.metric("Semantic Chunks", value=stats["chunks"])
kcol3.metric(
    "Last Response Latency",
    value=f"{st.session_state.last_latency_ms:.0f} ms",
    delta="SLA < 5,000 ms",
)
kcol4.metric("Synthesis Mode", value="Gemini API" if has_key else "Local Extractive")


# --- Navigation Tabs ---
tab_chat, tab_corpus, tab_bench = st.tabs(
    [
        "💬 Document Intelligence Q&A",
        "📄 Corpus & Clause Inspector",
        "📊 Retrieval Quality & Guardrail Benchmark",
    ]
)

with tab_chat:
    st.markdown("**Quick Enterprise Prompts & Guardrail Test:**")
    q_cols = st.columns([1.2, 1.2, 1.2, 1.1, 0.7])
    sample_prompts = [
        ("📜 MSA SLA & Uptime", "What is the guaranteed monthly uptime and Severity 1 response time in the MSA?"),
        ("⚖️ Liability & Termination", "What is the general liability cap and the cure period for material breach?"),
        ("🤖 AI HITL & Drift Rules", "When is Human-in-the-Loop required and what is the drift PSI threshold?"),
        ("🛡️ Test Guardrail (OOS)", "What is NVIDIA's closing stock price on NASDAQ today?"),
    ]
    for col, (btn_label, btn_prompt) in zip(q_cols[:4], sample_prompts):
        if col.button(btn_label, use_container_width=True):
            st.session_state.pending_prompt = btn_prompt
    if q_cols[4].button("🗑️ Clear", use_container_width=True):
        st.session_state.messages = []
        st.session_state.active_citation_selection = {}
        st.rerun()

    user_input = st.chat_input("Ask any question about your indexed contracts, security addenda, or AI policies...")
    active_prompt = user_input or st.session_state.pending_prompt
    if active_prompt:
        st.session_state.pending_prompt = None
        if not engine.chunks:
            st.error("No documents are indexed. Load sample contracts or upload a file from the sidebar.")
        else:
            with st.spinner("Retrieving hybrid FAISS + BM25 evidence and verifying citations..."):
                _handle_user_query(
                    engine=engine,
                    prompt=active_prompt,
                    top_k=top_k,
                    alpha_dense=alpha_dense,
                    min_relevance=min_relevance,
                    gemini_model=gemini_model,
                    session_api_key=session_api_key,
                )
            st.rerun()

    if not st.session_state.messages:
        st.info(
            "👋 **Ready to audit your enterprise knowledge base.** "
            "All 3 sample legal & compliance PDFs are pre-indexed. Click a quick prompt above or ask a multi-turn question below."
        )

    for msg_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant":
                citations = msg.get("citations", [])
                mode_display = html.escape(str(msg.get("mode", "unknown")).replace("_", " ").title())
                model_display = html.escape(str(msg.get("model_name", "unknown")))
                st.markdown(
                    f"""
                    <div class="answer-meta-row">
                        <span class="dm-pill">{mode_display}</span>
                        <span class="dm-pill">{model_display}</span>
                        <span class="dm-pill">Total {msg.get('total_ms', 0):.1f} ms</span>
                        <span class="dm-pill">Retrieval {msg.get('retrieval_ms', 0):.1f} ms</span>
                        <span class="dm-pill">Synthesis {msg.get('generation_ms', 0):.1f} ms</span>
                        <span class="dm-pill dm-pill-accent">Top Relevance {msg.get('top_relevance', 0):.2f}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if msg.get("rejected_out_of_scope"):
                    st.warning("Guardrail active: Out-of-scope query blocked with zero hallucinated claims.")
                elif citations:
                    st.markdown("**Source Citations** *(click a pill to inspect the full verbatim excerpt)*")
                    pill_cols = st.columns(len(citations))
                    selected_idx = st.session_state.active_citation_selection.get(msg_idx, 0)
                    for c_idx, (pcol, cit) in enumerate(zip(pill_cols, citations)):
                        label = _format_citation_button_label(cit, c_idx)
                        tooltip = (
                            f"{cit.get('document', 'Document')} — "
                            f"Page {cit.get('page_number', '?')} | "
                            f"Relevance {cit.get('relevance_score', 0):.2f}"
                        )
                        btn_type = "primary" if c_idx == selected_idx else "secondary"
                        if pcol.button(
                            label,
                            key=f"cit_{msg_idx}_{c_idx}",
                            type=btn_type,
                            help=tooltip,
                            use_container_width=True,
                        ):
                            st.session_state.active_citation_selection[msg_idx] = c_idx
                            selected_idx = c_idx

                    active_cit = citations[min(selected_idx, len(citations) - 1)]
                    _render_citation_card(active_cit)

                    with st.expander(f"View all {len(citations)} retrieved evidence passages"):
                        for cit in citations:
                            _render_citation_card(cit)


with tab_corpus:
    st.subheader("Indexed Enterprise Document Corpus")
    if not engine.doc_summaries:
        st.warning("No documents are currently indexed.")
    else:
        summary_df = pd.DataFrame(engine.doc_summaries)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Page & Clause Chunk Explorer")
        doc_names = sorted({c.source for c in engine.chunks})
        fcol1, fcol2 = st.columns([2, 1])
        chosen_doc = fcol1.selectbox("Filter by Document", options=["All Documents"] + doc_names)
        search_filter = fcol2.text_input("Filter chunks by keyword", placeholder="e.g. 99.95%, AES-256, HITL")

        filtered_chunks = [
            c
            for c in engine.chunks
            if (chosen_doc == "All Documents" or c.source == chosen_doc)
            and (not search_filter or search_filter.lower() in c.text.lower())
        ]
        st.caption(f"Showing {len(filtered_chunks)} of {len(engine.chunks)} indexed chunks.")

        for ch in filtered_chunks[:25]:
            with st.expander(f"📄 {ch.source} — Page {ch.page_number}/{ch.total_pages} | {ch.section}"):
                st.write(ch.text)
                st.caption(f"Chunk ID: {ch.chunk_id} · Characters: {len(ch.text)}")


with tab_bench:
    st.subheader("Automated Retrieval Quality & Zero-Hallucination Benchmark")
    st.markdown(
        "Evaluates **Hybrid RRF (FAISS + BM25)** against single-retriever baselines across "
        "12 grounded enterprise QA pairs and 6 adversarial out-of-scope queries."
    )

    metrics_path = Path("models/benchmark_metrics.json")
    run_btn = st.button("🚀 Run Live Benchmark Suite", type="primary")
    if run_btn or not metrics_path.exists():
        with st.spinner("Running automated Precision@K, Recall@K, Latency, and Guardrail benchmark..."):
            bench_data = run_full_benchmark(
                engine=engine,
                top_k=min(3, top_k),
                min_relevance=min_relevance,
                alpha_dense=alpha_dense,
            )
        st.success("Benchmark completed and saved to `models/benchmark_metrics.json` & `assets/`.")
    else:
        bench_data = json.loads(metrics_path.read_text(encoding="utf-8"))

    bsum = bench_data["summary"]
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Page Recall@3", f"{bsum['recall_at_3'] * 100:.1f}%")
    b2.metric("Doc Precision@3", f"{bsum['doc_precision_at_3'] * 100:.1f}%")
    b3.metric("MRR (Page-Level)", f"{bsum['mrr']:.3f}")
    b4.metric(
        "Mean / P95 Latency",
        f"{bsum['mean_latency_ms']:.0f} ms",
        delta=f"P95: {bsum['p95_latency_ms']:.0f} ms (<5s SLA)",
    )
    b5.metric("OOS Rejection Rate", f"{bsum['out_of_scope_rejection_rate'] * 100:.1f}%")

    st.divider()
    col_left, col_right = st.columns(2)
    chart1 = Path("assets/retrieval_benchmark.png")
    chart2 = Path("assets/latency_and_guardrails.png")
    if chart1.exists():
        col_left.image(str(chart1), caption="Dense vs BM25 vs Hybrid RRF Ablation", use_container_width=True)
    if chart2.exists():
        col_right.image(str(chart2), caption="Latency SLA & Guardrail KPI Summary", use_container_width=True)

    st.subheader("Retriever Ablation Table")
    comp_rows = list(bench_data["retriever_comparison"].values())
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.subheader("Per-Query Evaluation Audit Log")
    cases_df = pd.DataFrame(bench_data["per_case_results"])
    st.dataframe(cases_df, use_container_width=True, hide_index=True)
