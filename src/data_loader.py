"""
DocuMind Multi-Document Ingestion & Semantic Chunking Pipeline.

Supports PDF (via PyMuPDF / pypdf) and TXT/Markdown files with strict
page-number metadata preservation, recursive semantic chunking via
langchain-text-splitters, and automatic generation of realistic multi-page
enterprise legal & compliance sample PDFs.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import pymupdf  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DEFAULT_SAMPLE_DIR = Path("data/sample_docs")
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

_SECTION_PATTERN = re.compile(
    r"^(?:SECTION|ARTICLE|CLAUSE)?\s*(\d+(?:\.\d+)*[.:]?\s+[A-Z][^\n]{3,80}|#{1,4}\s+[^\n]{3,80})",
    re.MULTILINE,
)


@dataclass
class DocumentChunk:
    """Represents an indexed text chunk with verifiable provenance metadata."""

    chunk_id: str
    text: str
    source: str
    page_number: int
    total_pages: int
    file_type: str
    section: str = "General"
    char_start: int = 0
    char_end: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_section(text: str, fallback: str = "General") -> str:
    """Extract the most prominent section heading from a chunk."""
    match = _SECTION_PATTERN.search(text)
    if match:
        heading = match.group(0).strip().lstrip("#").strip()
        return heading[:90]
    for line in text.splitlines():
        stripped = line.strip()
        if 5 <= len(stripped) <= 85 and (
            stripped.isupper() or re.match(r"^\d+\.\s+[A-Z]", stripped)
        ):
            return stripped
    return fallback


def extract_pages_from_pdf(
    source: str | Path | bytes,
    filename: str | None = None,
    backend: Literal["auto", "pymupdf", "pypdf"] = "auto",
) -> list[tuple[int, str]]:
    """
    Extract (1-based page_number, text) pairs from a PDF path or raw bytes.

    Uses PyMuPDF (`fitz`) by default for high-fidelity layout extraction and
    falls back to `pypdf` if requested or if PyMuPDF fails.
    """
    raw_bytes: bytes
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        raw_bytes = path.read_bytes()
        filename = filename or path.name
    else:
        raw_bytes = source
        filename = filename or "uploaded.pdf"

    pages: list[tuple[int, str]] = []

    if backend in ("auto", "pymupdf"):
        try:
            with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
                for idx, page in enumerate(doc, start=1):
                    text = _clean_text(page.get_text("text") or "")
                    if text:
                        pages.append((idx, text))
            if pages or backend == "pymupdf":
                return pages
        except Exception:
            if backend == "pymupdf":
                raise

    reader = PdfReader(io.BytesIO(raw_bytes))
    for idx, page in enumerate(reader.pages, start=1):
        text = _clean_text(page.extract_text() or "")
        if text:
            pages.append((idx, text))
    return pages


def extract_pages_from_text(
    source: str | Path | bytes,
    filename: str | None = None,
    virtual_page_chars: int = 2400,
) -> list[tuple[int, str]]:
    """
    Extract (1-based page_number, text) pairs from TXT or Markdown files.

    Respects explicit form-feed (`\\f`) page markers if present; otherwise
    assigns deterministic logical pages based on paragraph boundaries.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {path}")
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        filename = filename or path.name
    else:
        raw_text = source.decode("utf-8", errors="replace")

    if "\f" in raw_text:
        segments = [_clean_text(seg) for seg in raw_text.split("\f")]
        return [(i + 1, seg) for i, seg in enumerate(segments) if seg]

    cleaned = _clean_text(raw_text)
    if not cleaned:
        return []

    paragraphs = cleaned.split("\n\n")
    pages: list[tuple[int, str]] = []
    buffer: list[str] = []
    current_len = 0
    page_num = 1

    for para in paragraphs:
        if buffer and current_len + len(para) > virtual_page_chars:
            pages.append((page_num, "\n\n".join(buffer)))
            page_num += 1
            buffer = [para]
            current_len = len(para)
        else:
            buffer.append(para)
            current_len += len(para) + 2

    if buffer:
        pages.append((page_num, "\n\n".join(buffer)))
    return pages


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    source_name: str,
    file_type: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """
    Chunk extracted pages using LangChain RecursiveCharacterTextSplitter while
    preserving exact 1-based page numbers and section context.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    total_pages = max((p for p, _ in pages), default=0)
    chunks: list[DocumentChunk] = []
    last_section = "General"

    for page_num, page_text in pages:
        split_texts = splitter.split_text(page_text)
        cursor = 0
        for local_idx, chunk_text in enumerate(split_texts):
            clean_chunk = chunk_text.strip()
            if not clean_chunk:
                continue
            pos = page_text.find(clean_chunk[:40], cursor)
            char_start = pos if pos >= 0 else cursor
            char_end = char_start + len(clean_chunk)
            cursor = max(cursor, char_start + 1)

            section = _detect_section(clean_chunk, fallback=last_section)
            last_section = section

            digest = hashlib.sha1(
                f"{source_name}:{page_num}:{local_idx}:{clean_chunk[:64]}".encode("utf-8")
            ).hexdigest()[:10]
            chunk_id = f"{Path(source_name).stem}_p{page_num}_c{local_idx}_{digest}"

            meta = {
                "source": source_name,
                "page_number": page_num,
                "total_pages": total_pages,
                "file_type": file_type,
                "section": section,
                "char_start": char_start,
                "char_end": char_end,
            }
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=clean_chunk,
                    source=source_name,
                    page_number=page_num,
                    total_pages=total_pages,
                    file_type=file_type,
                    section=section,
                    char_start=char_start,
                    char_end=char_end,
                    metadata=meta,
                )
            )
    return chunks


def ingest_file(
    file_path: str | Path,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
    pdf_backend: Literal["auto", "pymupdf", "pypdf"] = "auto",
) -> tuple[list[DocumentChunk], dict[str, Any]]:
    """Ingest a single PDF, TXT, or Markdown file from disk."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}' for {path.name}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        pages = extract_pages_from_pdf(path, filename=path.name, backend=pdf_backend)
        file_type = "pdf"
    else:
        pages = extract_pages_from_text(path, filename=path.name)
        file_type = ext.lstrip(".")

    chunks = chunk_pages(
        pages=pages,
        source_name=path.name,
        file_type=file_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    summary = {
        "filename": path.name,
        "file_type": file_type,
        "pages": len(pages),
        "chunks": len(chunks),
        "characters": sum(len(text) for _, text in pages),
        "path": str(path),
    }
    return chunks, summary


def ingest_bytes(
    filename: str,
    raw_bytes: bytes,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
    pdf_backend: Literal["auto", "pymupdf", "pypdf"] = "auto",
) -> tuple[list[DocumentChunk], dict[str, Any]]:
    """Ingest a single uploaded PDF, TXT, or Markdown payload from memory."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}' for {filename}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        pages = extract_pages_from_pdf(raw_bytes, filename=filename, backend=pdf_backend)
        file_type = "pdf"
    else:
        pages = extract_pages_from_text(raw_bytes, filename=filename)
        file_type = ext.lstrip(".")

    chunks = chunk_pages(
        pages=pages,
        source_name=filename,
        file_type=file_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    summary = {
        "filename": filename,
        "file_type": file_type,
        "pages": len(pages),
        "chunks": len(chunks),
        "characters": sum(len(text) for _, text in pages),
        "path": f"memory://{filename}",
    }
    return chunks, summary


def load_documents(
    sources: str | Path | Sequence[str | Path],
    chunk_size: int = 750,
    chunk_overlap: int = 120,
    pdf_backend: Literal["auto", "pymupdf", "pypdf"] = "auto",
) -> tuple[list[DocumentChunk], list[dict[str, Any]]]:
    """
    Ingest a directory of documents or a list of file paths into DocumentChunks.
    """
    paths: list[Path] = []
    if isinstance(sources, (str, Path)):
        root = Path(sources)
        if root.is_dir():
            paths = sorted(
                p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        elif root.is_file():
            paths = [root]
        else:
            raise FileNotFoundError(f"Source path not found: {root}")
    else:
        for item in sources:
            p = Path(item)
            if p.is_dir():
                paths.extend(
                    sorted(
                        sub
                        for sub in p.iterdir()
                        if sub.is_file() and sub.suffix.lower() in SUPPORTED_EXTENSIONS
                    )
                )
            elif p.is_file():
                paths.append(p)
            else:
                raise FileNotFoundError(f"Source path not found: {p}")

    all_chunks: list[DocumentChunk] = []
    summaries: list[dict[str, Any]] = []
    for path in paths:
        doc_chunks, doc_summary = ingest_file(
            path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            pdf_backend=pdf_backend,
        )
        all_chunks.extend(doc_chunks)
        summaries.append(doc_summary)
    return all_chunks, summaries


def ingest_uploaded_files(
    files: Iterable[tuple[str, bytes]],
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> tuple[list[DocumentChunk], list[dict[str, Any]]]:
    """Ingest multiple in-memory uploaded files `(filename, bytes)`."""
    all_chunks: list[DocumentChunk] = []
    summaries: list[dict[str, Any]] = []
    for filename, raw_bytes in files:
        doc_chunks, doc_summary = ingest_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(doc_chunks)
        summaries.append(doc_summary)
    return all_chunks, summaries


# ---------------------------------------------------------------------------
# Sample Enterprise Legal & Compliance PDF Generator
# ---------------------------------------------------------------------------

def _build_pdf_styles():
    base = getSampleStyleSheet()
    styles = {
        "doc_title": ParagraphStyle(
            "DocTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=22,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=6,
        ),
        "doc_subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#475569"),
            spaceAfter=14,
        ),
        "h1": ParagraphStyle(
            "SectionH1",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=10,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyTextClean",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=8,
        ),
        "bullet": ParagraphStyle(
            "BulletClean",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.8,
            leading=14,
            leftIndent=16,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=5,
        ),
    }
    return styles


def _render_multipage_pdf(
    output_path: Path,
    header_label: str,
    title: str,
    subtitle: str,
    pages_spec: list[list[dict[str, Any]]],
) -> Path:
    """Render a multi-page enterprise PDF with consistent headers and page numbers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_pdf_styles()

    def _draw_chrome(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(0.75 * inch, 10.55 * inch, header_label)
        canvas.line(0.75 * inch, 10.48 * inch, 7.75 * inch, 10.48 * inch)
        canvas.line(0.75 * inch, 0.65 * inch, 7.75 * inch, 0.65 * inch)
        canvas.drawString(
            0.75 * inch,
            0.48 * inch,
            "CONFIDENTIAL — ENTERPRISE REFERENCE DOCUMENT (SYNTHETIC SAMPLE)",
        )
        canvas.drawRightString(7.75 * inch, 0.48 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title=title,
    )

    story: list[Any] = [
        Paragraph(title, styles["doc_title"]),
        Paragraph(subtitle, styles["doc_subtitle"]),
    ]

    for page_idx, blocks in enumerate(pages_spec):
        if page_idx > 0:
            story.append(PageBreak())
        for block in blocks:
            btype = block["type"]
            if btype == "h1":
                story.append(Paragraph(block["text"], styles["h1"]))
            elif btype == "body":
                story.append(Paragraph(block["text"], styles["body"]))
            elif btype == "bullet":
                story.append(Paragraph(f"• {block['text']}", styles["bullet"]))
            elif btype == "table":
                tbl = Table(block["rows"], colWidths=block.get("col_widths"))
                tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTSIZE", (0, 0), (-1, -1), 9),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 6),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                            ("TOPPADDING", (0, 0), (-1, -1), 5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ]
                    )
                )
                story.append(Spacer(1, 4))
                story.append(tbl)
                story.append(Spacer(1, 8))

    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
    return output_path


def generate_sample_pdfs(
    output_dir: str | Path = DEFAULT_SAMPLE_DIR,
    force: bool = False,
) -> list[Path]:
    """
    Auto-generate 3 realistic multi-page enterprise legal & governance PDFs
    in `data/sample_docs/` so DocuMind runs out of the box with zero setup.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    msa_path = out_dir / "Enterprise_Master_Services_Agreement.pdf"
    ai_policy_path = out_dir / "AI_Governance_Compliance_Policy.pdf"
    sec_path = out_dir / "Enterprise_Information_Security_Addendum.pdf"

    targets = [msa_path, ai_policy_path, sec_path]
    if not force and all(p.exists() and p.stat().st_size > 1024 for p in targets):
        return targets

    # 1. Enterprise Master Services Agreement (4 pages)
    msa_pages = [
        [
            {"type": "h1", "text": "1. PARTIES, DEFINITIONS & SCOPE OF SERVICES"},
            {
                "type": "body",
                "text": (
                    "This Enterprise Master Services Agreement ('Agreement' or 'MSA') is entered into "
                    "as of January 15, 2026 ('Effective Date') by and between Apex Global Technologies Inc., "
                    "a Delaware corporation with principal offices at 500 Market Street, Suite 1200, San Francisco, CA "
                    "('Provider'), and Meridian Financial Holdings LLC, a Delaware limited liability company ('Client')."
                ),
            },
            {
                "type": "body",
                "text": (
                    "1.1 Authorized Services. Provider shall deliver the enterprise cloud document intelligence "
                    "platform, API microservices, and dedicated tenant vector indexing environments specified in "
                    "each executed Order Form. Provider warrants that the Production Environment shall achieve a "
                    "Monthly Uptime Percentage of at least 99.95%, excluding scheduled maintenance windows announced "
                    "at least 72 hours in advance."
                ),
            },
            {
                "type": "h1",
                "text": "2. SERVICE LEVEL AGREEMENT (SLA) & SUPPORT CREDITS"},
            {
                "type": "body",
                "text": (
                    "2.1 Incident Response Targets. Severity 1 (Production Outage) incidents require initial "
                    "engineering response within 15 minutes on a 24/7/365 basis. Severity 2 (Degraded Performance) "
                    "incidents require response within 2 hours. Severity 3 (General Inquiry) tickets are answered "
                    "within 1 business day."
                ),
            },
            {
                "type": "table",
                "col_widths": [2.2 * inch, 2.2 * inch, 2.4 * inch],
                "rows": [
                    ["Monthly Uptime", "SLA Tier", "Service Credit (% Monthly Fee)"],
                    ["99.95% - 100.0%", "Compliant", "0% (Target Met)"],
                    ["99.50% - 99.94%", "Minor Breach", "10% Service Credit"],
                    ["99.00% - 99.49%", "Moderate Breach", "25% Service Credit"],
                    ["Below 99.00%", "Severe Breach", "50% Service Credit + Cure Option"],
                ],
            },
        ],
        [
            {"type": "h1", "text": "3. FEES, INVOICING & PAYMENT TERMS"},
            {
                "type": "body",
                "text": (
                    "3.1 Subscription Fees & Net 30 Terms. Client shall pay all undisputed fees specified in "
                    "applicable Order Forms within thirty (30) calendar days of invoice receipt ('Net 30'). "
                    "Overdue undisputed balances accrue interest at 1.5% per month or the maximum rate permitted "
                    "by applicable law, whichever is lower."
                ),
            },
            {
                "type": "body",
                "text": (
                    "3.2 Renewal Price Cap. Upon renewal of any multi-year Subscription Term, Provider may "
                    "increase recurring annual platform fees by no more than the lesser of 4.0% or the year-over-year "
                    "Consumer Price Index (CPI-U) adjustment, provided written notice is delivered at least "
                    "ninety (90) days prior to the renewal date."
                ),
            },
            {"type": "h1", "text": "4. INTELLECTUAL PROPERTY & CUSTOMER DATA OWNERSHIP"},
            {
                "type": "body",
                "text": (
                    "4.1 Client Data Ownership. Client retains all right, title, and interest in and to all "
                    "documents, contracts, embeddings derived exclusively for Client's tenant, prompts, and "
                    "outputs ('Client Data'). Provider shall never use Client Data to train, fine-tune, or "
                    "improve shared foundation models or third-party AI systems."
                ),
            },
            {
                "type": "body",
                "text": (
                    "4.2 Provider Platform IP. Provider retains exclusive ownership of the DocuMind retrieval "
                    "orchestration engine, software source code, connectors, and benchmarking tooling. Client "
                    "receives a non-exclusive, worldwide, non-transferable license during the Subscription Term "
                    "for internal enterprise operations."
                ),
            },
        ],
        [
            {"type": "h1", "text": "5. CONFIDENTIALITY & DATA BREACH NOTIFICATION"},
            {
                "type": "body",
                "text": (
                    "5.1 Confidentiality Obligations. Each party agrees to protect the other party's Confidential "
                    "Information using at least the same degree of care it uses for its own sensitive records, "
                    "and never less than a reasonable standard of care. Confidentiality obligations survive "
                    "termination of this Agreement for five (5) years, and indefinitely for trade secrets."
                ),
            },
            {
                "type": "body",
                "text": (
                    "5.2 Security Incident Notification. Provider shall notify Client's Chief Information Security "
                    "Officer in writing within seventy-two (72) hours after confirming any unauthorized access, "
                    "disclosure, or exfiltration of Client Data, including root-cause telemetry and remediation steps."
                ),
            },
            {"type": "h1", "text": "6. INDEMNIFICATION & LIMITATION OF LIABILITY"},
            {
                "type": "body",
                "text": (
                    "6.1 Liability Cap. Except for Excluded Claims, each party's aggregate cumulative liability "
                    "arising out of or relating to this Agreement shall not exceed the total fees paid or payable "
                    "by Client during the twelve (12) months immediately preceding the event giving rise to liability "
                    "(the 'General Liability Cap')."
                ),
            },
            {
                "type": "body",
                "text": (
                    "6.2 Super-Cap & Uncapped Carve-Outs. Excluded Claims comprising (a) third-party intellectual "
                    "property infringement indemnification by Provider, (b) gross negligence or willful misconduct, "
                    "and (c) breach of Section 5 (Confidentiality) resulting in unauthorized PII exposure are "
                    "subject to a heightened super-cap equal to three times (3x) the General Liability Cap."
                ),
            },
        ],
        [
            {"type": "h1", "text": "7. TERM, TERMINATION & POST-TERMINATION EXIT"},
            {
                "type": "body",
                "text": (
                    "7.1 Initial Term & Cure Period. This Agreement commences on the Effective Date for an initial "
                    "term of thirty-six (36) months. Either party may terminate for cause if the other party commits "
                    "a material breach and fails to cure such breach within thirty (30) calendar days after receiving "
                    "detailed written notice."
                ),
            },
            {
                "type": "body",
                "text": (
                    "7.2 Termination for Convenience. Client may terminate an Order Form for convenience upon "
                    "sixty (60) days' prior written notice, subject to an early termination fee equal to 25% of "
                    "the remaining unpaid fees under that Order Form. Upon termination, Provider must make all "
                    "Client Data available for export for 45 days and cryptographically purge all replicas within "
                    "60 days thereafter."
                ),
            },
            {"type": "h1", "text": "8. GOVERNING LAW & DISPUTE RESOLUTION"},
            {
                "type": "body",
                "text": (
                    "8.1 Governing Law & Arbitration. This Agreement is governed by the laws of the State of "
                    "Delaware without regard to conflict-of-law principles. Any dispute not resolved through "
                    "executive escalation within 30 days shall be settled by binding arbitration administered by "
                    "JAMS in Wilmington, Delaware before a panel of three arbitrators."
                ),
            },
        ],
    ]
    _render_multipage_pdf(
        msa_path,
        header_label="APEX GLOBAL TECHNOLOGIES INC. | ENTERPRISE MSA (DOC-MSA-2026)",
        title="Enterprise Master Services Agreement",
        subtitle="Contract ID: MSA-2026-MERIDIAN-01 | Effective Date: January 15, 2026 | Version 2.4",
        pages_spec=msa_pages,
    )

    # 2. AI Governance & Compliance Policy (4 pages)
    ai_pages = [
        [
            {"type": "h1", "text": "1. POLICY PURPOSE, REGULATORY ALIGNMENT & SCOPE"},
            {
                "type": "body",
                "text": (
                    "This Enterprise AI Governance & Compliance Policy (Policy ID: AIGOV-POL-003, Revision 3.2) "
                    "establishes mandatory controls for designing, deploying, and auditing Generative AI, "
                    "Retrieval-Augmented Generation (RAG), and predictive ML systems across all business units. "
                    "Controls align with the EU AI Act, NIST AI Risk Management Framework (AI RMF 1.0), and "
                    "ISO/IEC 42001."
                ),
            },
            {"type": "h1", "text": "2. AI RISK CLASSIFICATION TIERS"},
            {
                "type": "table",
                "col_widths": [1.5 * inch, 2.7 * inch, 2.6 * inch],
                "rows": [
                    ["Risk Tier", "Example Enterprise Use Cases", "Mandatory Governance Controls"],
                    ["Tier 1: Prohibited", "Social scoring, subliminal manipulation, unconsented biometric scraping", "Strictly banned; immediate deployment block"],
                    ["Tier 2: High-Risk", "Credit underwriting, automated hiring screening, legal contract sign-off", "AI Ethics Board approval, HITL mandatory, quarterly bias audit"],
                    ["Tier 3: Limited-Risk", "Internal RAG search assistants, customer support chatbots, summarization", "Disclosure banner, citation grounding, drift monitoring"],
                    ["Tier 4: Minimal-Risk", "Code formatting, spam filtering, internal document indexing", "Standard SDLC review and logging"],
                ],
            },
        ],
        [
            {"type": "h1", "text": "3. HUMAN-IN-THE-LOOP (HITL) & MODEL APPROVAL MANDATES"},
            {
                "type": "body",
                "text": (
                    "3.1 Mandatory Human Oversight. No Tier 2 (High-Risk) AI system may execute a binding legal, "
                    "credit, employment, or regulatory compliance decision autonomously. A qualified human reviewer "
                    "must inspect the model output, verify supporting citations, and record explicit approval "
                    "before action is taken."
                ),
            },
            {
                "type": "body",
                "text": (
                    "3.2 Model Risk Committee Sign-Off. Prior to production promotion, every Tier 2 and Tier 3 "
                    "system must submit a Model Card documenting training data lineage, evaluation benchmarks "
                    "(Precision@K, Recall@K, hallucination rejection rate), and rollback runbooks."
                ),
            },
            {"type": "h1", "text": "4. DATA PRIVACY & FOUNDATION MODEL RESTRICTIONS"},
            {
                "type": "bullet",
                "text": (
                    "Zero Public Model Training: Submitting Confidential Information, customer PII, or regulated "
                    "financial records to consumer/public LLM endpoints that retain prompts for training is "
                    "strictly prohibited."
                ),
            },
            {
                "type": "bullet",
                "text": (
                    "Enterprise Zero-Retention Endpoints: External LLM inference (including Google Gemini API "
                    "integrations) must operate exclusively under zero-data-retention enterprise agreements or "
                    "local air-gapped extractive fallback mode."
                ),
            },
        ],
        [
            {"type": "h1", "text": "5. HALLUCINATION GUARDRAILS & GROUNDING CONTROLS"},
            {
                "type": "body",
                "text": (
                    "5.1 Verifiable Citation Mandate. Every enterprise RAG assistant must attach verifiable "
                    "source attribution—including exact document filename, page number, relevance score, and "
                    "verbatim context snippet—for every factual claim returned to users."
                ),
            },
            {
                "type": "body",
                "text": (
                    "5.2 Zero-Hallucination Rejection Threshold. When hybrid retrieval confidence falls below "
                    "the configured Minimum Relevance Threshold or the query falls outside the indexed knowledge "
                    "corpus, the system must abstain from answering and issue an explicit out-of-scope refusal. "
                    "Production RAG pipelines must achieve at least 95% out-of-scope hallucination rejection "
                    "and answer latency under 5.0 seconds."
                ),
            },
            {"type": "h1", "text": "6. BIAS AUDITING & PRODUCTION DRIFT MONITORING"},
            {
                "type": "body",
                "text": (
                    "6.1 Fairness & Drift Thresholds. High-Risk systems must undergo quarterly bias audits "
                    "ensuring demographic parity difference remains <= 0.05 across protected classes. Embedding "
                    "and query distribution drift exceeding a Population Stability Index (PSI) of 0.25 triggers "
                    "mandatory index recalibration within 5 business days."
                ),
            },
        ],
        [
            {"type": "h1", "text": "7. AI INCIDENT ESCALATION & AUDIT LOG RETENTION"},
            {
                "type": "body",
                "text": (
                    "7.1 Escalation SLA. Any suspected AI hallucination causing external regulatory or financial "
                    "impact, prompt injection bypass, or unauthorized data leakage must be escalated to the AI "
                    "Governance Officer and CISO within four (4) hours of detection."
                ),
            },
            {
                "type": "body",
                "text": (
                    "7.2 Immutable Audit Logs. All production RAG queries, retrieved chunk identifiers, "
                    "relevance scores, model identifiers, and timestamps must be archived in tamper-evident "
                    "audit storage for a minimum of twenty-four (24) months to support external SOC 2 Type II "
                    "and EU AI Act inspections."
                ),
            },
        ],
    ]
    _render_multipage_pdf(
        ai_policy_path,
        header_label="ENTERPRISE RISK & COMPLIANCE | AI GOVERNANCE POLICY (AIGOV-POL-003)",
        title="Enterprise AI Governance & Compliance Policy",
        subtitle="Policy ID: AIGOV-POL-003 | Revision 3.2 | Effective Date: February 1, 2026",
        pages_spec=ai_pages,
    )

    # 3. Enterprise Information Security Addendum (3 pages)
    sec_pages = [
        [
            {"type": "h1", "text": "1. CRYPTOGRAPHIC STANDARDS & DATA PROTECTION"},
            {
                "type": "body",
                "text": (
                    "This Information Security Addendum ('Security Addendum') forms an integral part of the "
                    "Enterprise Master Services Agreement and defines mandatory technical safeguards for all "
                    "hosted vector indices, document repositories, and API services."
                ),
            },
            {
                "type": "body",
                "text": (
                    "1.1 Encryption at Rest and in Transit. All Client Data, uploaded PDFs, and serialized FAISS "
                    "vector indices must be encrypted at rest using AES-256-GCM with customer-managed KMS keys "
                    "rotated every ninety (90) days. All network traffic must enforce TLS 1.3 or higher with "
                    "forward-secret cipher suites."
                ),
            },
            {"type": "h1", "text": "2. IDENTITY, ACCESS CONTROL & AUTHENTICATION"},
            {
                "type": "bullet",
                "text": (
                    "Single Sign-On & MFA: Production consoles and administrative APIs require SAML 2.0 / OIDC "
                    "enterprise SSO enforced with phishing-resistant Multi-Factor Authentication (MFA)."
                ),
            },
            {
                "type": "bullet",
                "text": (
                    "Least-Privilege RBAC: Role-Based Access Control separates Document Administrators, Legal "
                    "Reviewers, and Read-Only Auditors, with quarterly access recertification."
                ),
            },
        ],
        [
            {"type": "h1", "text": "3. VULNERABILITY MANAGEMENT & PENETRATION TESTING"},
            {
                "type": "table",
                "col_widths": [1.8 * inch, 1.8 * inch, 3.2 * inch],
                "rows": [
                    ["CVSS v3.1 Severity", "Remediation SLA", "Verification Requirement"],
                    ["Critical (9.0 - 10.0)", "24 Hours", "Emergency patch + CISO sign-off"],
                    ["High (7.0 - 8.9)", "7 Calendar Days", "Automated container rescan + staging verification"],
                    ["Medium (4.0 - 6.9)", "30 Calendar Days", "Scheduled sprint remediation"],
                    ["Low (0.1 - 3.9)", "90 Calendar Days", "Next maintenance release cycle"],
                ],
            },
            {
                "type": "body",
                "text": (
                    "3.1 Independent Penetration Testing & SOC 2. Provider shall commission an independent "
                    "CREST-certified third-party penetration test at least annually and maintain continuous "
                    "SOC 2 Type II and ISO 27001 certifications, providing executive attestation reports to "
                    "Client upon request."
                ),
            },
        ],
        [
            {"type": "h1", "text": "4. BUSINESS CONTINUITY, DISASTER RECOVERY & SUBPROCESSORS"},
            {
                "type": "body",
                "text": (
                    "4.1 Recovery Objectives. Provider maintains active-active multi-zone redundancy with a "
                    "Recovery Time Objective (RTO) of no more than four (4) hours and a Recovery Point Objective "
                    "(RPO) of no more than fifteen (15) minutes. Automated failover drills are executed semi-annually."
                ),
            },
            {
                "type": "body",
                "text": (
                    "4.2 Subprocessor Governance. Provider shall maintain a public list of authorized subprocessors "
                    "and provide Client at least thirty (30) days' prior written notice before engaging any new "
                    "subprocessor that processes Client Data. Client retains the right to object on reasonable "
                    "data-protection grounds within 15 days of notice."
                ),
            },
        ],
    ]
    _render_multipage_pdf(
        sec_path,
        header_label="ENTERPRISE SECURITY ADDENDUM | INFOSYS-SEC-2026",
        title="Enterprise Information Security & Resilience Addendum",
        subtitle="Exhibit B to MSA-2026-MERIDIAN-01 | Classification: Confidential",
        pages_spec=sec_pages,
    )

    return targets
