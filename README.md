# 🛡️ DocuMind — Enterprise Retrieval-Augmented Document Intelligence Assistant

[![Live Demo](https://img.shields.io/badge/🚀_Live_Interactive_App-Streamlit_Cloud-1E3A8A?style=for-the-badge&logo=streamlit&logoColor=white)](https://documind-rag-assist.streamlit.app)

> **🌐 Live Cloud Deployment:** **[https://documind-rag-assist.streamlit.app](https://documind-rag-assist.streamlit.app)**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Microservice-009688?style=flat-square&logo=fastapi&logoColor=white)](api.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-Command_Center-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](app.py)
[![FAISS + BM25](https://img.shields.io/badge/Retrieval-Hybrid_FAISS_%2B_BM25_RRF-1E3A8A?style=flat-square)](src/model.py)

## 🎯 Business Problem & Objective

Enterprise legal, risk, and compliance teams spend hours manually auditing multi-page Master Services Agreements (MSAs), AI governance policies, and security addenda—while generic LLM chatbots frequently hallucinate clauses or fail to trace claims back to exact pages.

**DocuMind** is an enterprise-grade Retrieval-Augmented Generation (RAG) platform that pairs **Hybrid Dense + Sparse Retrieval (FAISS + BM25 via Reciprocal Rank Fusion)** with **strict zero-hallucination guardrails** and **verifiable page-level source attribution**. It runs out of the box with pre-loaded multi-page enterprise legal PDFs, supports **Google Gemini API** (`gemini-3.8-flash` / `gemini-4-neon`), and includes an **automatic extractive local synthesis fallback** when no API key is configured.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Multi-Document Ingestion<br/>(PDF via PyMuPDF/pypdf, TXT, MD)"] --> B["Page-Aware Chunking<br/>(RecursiveCharacterTextSplitter)"]
    B --> C1["Dense Vector Index<br/>(FAISS + BAAI/bge-small-en-v1.5)"]
    B --> C2["Sparse Lexical Index<br/>(BM25Okapi)"]
    C1 --> D["Reciprocal Rank Fusion<br/>(Weighted RRF + Calibrated Score)"]
    C2 --> D
    E["User Query + Multi-Turn Memory"] --> D
    D --> F{"Zero-Hallucination<br/>Confidence Guardrail"}
    F -- "Below Threshold / OOS" --> G["Explicit Refusal<br/>(Zero Fabricated Claims)"]
    F -- "Verified Grounding" --> H{"GOOGLE_API_KEY<br/>Configured?"}
    H -- "Yes" --> I["Google Gemini Synthesis<br/>(gemini-3.8-flash / gemini-4-neon)"]
    H -- "No / Offline" --> J["Extractive Local Synthesis<br/>(Zero-Key Fallback)"]
    I --> K["Verifiable Citations<br/>[Document | Page X | Score] + Highlighted Snippets"]
    J --> K
    K --> L["Streamlit Command Center (app.py)<br/>& FastAPI Microservice (api.py)"]
```

---

## 📊 Verified Retrieval & Guardrail Benchmark

Evaluated via `python -m src.explain` (`models/benchmark_metrics.json`) across **18 curated queries** (12 grounded enterprise legal/security/governance QA pairs + 6 adversarial out-of-scope queries) on the 3 built-in multi-page PDFs (24 chunks) using `BAAI/bge-small-en-v1.5` + `FAISS` + `BM25Okapi`:

| KPI Metric | Hybrid RRF Result | Target SLA / Threshold |
| :--- | :---: | :---: |
| **Page-Level Recall@3** | **81.25%** (`0.8125`) | ≥ 75% |
| **Page-Level Recall@5** | **88.19%** (`0.8819`) | ≥ 80% |
| **Document Precision@3** | **83.33%** (`0.8333`) | ≥ 75% |
| **Page-Level Hit Rate@3** | **100.0%** (`1.0000`) | ≥ 90% |
| **Mean Reciprocal Rank (MRR)** | **0.9583** | ≥ 0.85 |
| **Mean End-to-End Latency** | **52.69 ms** | < 5,000 ms |
| **P95 End-to-End Latency** | **100.89 ms** | < 5,000 ms |
| **Citation Grounding Rate** | **100.0%** (`12/12`) | ≥ 95% |
| **Out-of-Scope Hallucination Rejection** | **100.0%** (`6/6`) | ≥ 95% |
| **False Refusal Rate** | **0.0%** (`0/12`) | ≤ 5% |

### Retriever Ablation (`Dense` vs `BM25` vs `Hybrid RRF`)

| Mode | Doc Precision@3 | Page Recall@3 | Page Recall@5 | MRR | Mean Retrieval Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense (FAISS + BGE)** | 0.8889 | 0.8125 | 0.8819 | 0.9583 | 24.05 ms |
| **Sparse (BM25Okapi)** | 0.8056 | 0.8542 | 0.8958 | 1.0000 | 23.91 ms |
| **Hybrid (Weighted RRF)** | 0.8333 | 0.8125 | 0.8819 | 0.9583 | 24.05 ms |

![Retriever Ablation](assets/retrieval_benchmark.png)
![Latency and Guardrails](assets/latency_and_guardrails.png)

---

## 📁 Repository Structure

```text
DocuMind-RAG-Assistant/
├── app.py                        # Streamlit Enterprise Legal & Knowledge Command Center
├── api.py                        # FastAPI microservice (POST /query, POST /ingest, GET /health)
├── Dockerfile                    # Production multi-interface container (Streamlit / FastAPI)
├── requirements.txt              # Python dependencies
├── data/
│   └── sample_docs/              # Auto-generated multi-page enterprise legal/governance PDFs
│       ├── Enterprise_Master_Services_Agreement.pdf
│       ├── AI_Governance_Compliance_Policy.pdf
│       └── Enterprise_Information_Security_Addendum.pdf
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # PyMuPDF/pypdf & TXT/MD ingestion + semantic chunking + sample PDF generator
│   ├── model.py                  # Hybrid FAISS + BM25 RRF engine, memory, guardrails & Gemini/local synthesis
│   └── explain.py                # Verifiable citation attribution & automated benchmark suite
├── models/
│   └── benchmark_metrics.json    # Automated evaluation benchmark metrics
├── assets/
│   ├── retrieval_benchmark.png   # Dense vs BM25 vs Hybrid RRF ablation plot
│   └── latency_and_guardrails.png# Per-query latency vs 5s SLA & guardrail KPI chart
├── notebooks/
│   └── 01_rag_exploration_and_eval.ipynb
└── tests/
    └── test_documind.py          # End-to-end pytest suite
```

---

## 🚀 Quickstart

### 1. Local Environment Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch Streamlit Command Center
```bash
streamlit run app.py
```
The 3 enterprise sample PDFs in `data/sample_docs/` are automatically loaded on startup so you can query immediately with zero external files or API keys.

### 3. Launch FastAPI Microservice
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

**Example API Calls:**
```bash
# Health check
curl http://localhost:8000/health

# Query indexed enterprise documents
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the guaranteed monthly uptime in the MSA?", "top_k": 4}'

# Ingest additional PDF/TXT/MD documents
curl -X POST http://localhost:8000/ingest \
  -F "files=@path/to/contract.pdf" \
  -F "load_samples=false"
```

### 4. Run Automated Benchmark & Test Suite
```bash
python -m src.explain
pytest -v
```

### 5. Docker Deployment
```bash
docker build -t documind-rag .

# Run Streamlit Command Center (port 8501)
docker run -p 8501:8501 -e GOOGLE_API_KEY="your-key-optional" documind-rag

# Or run FastAPI Microservice (port 8000)
docker run -p 8000:8000 -e GOOGLE_API_KEY="your-key-optional" documind-rag \
  uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## 🔐 Streamlit Secrets & Google Gemini Setup

DocuMind works out of the box **without an API key** via its automatic **Extractive Local Synthesis Fallback**. To enable generative synthesis with Google Gemini (`gemini-3.8-flash` or `gemini-4-neon`):

### Local Development (`.streamlit/secrets.toml`)
Create `.streamlit/secrets.toml` (already listed in `.gitignore` so secrets are never committed):
```toml
GOOGLE_API_KEY = "your-google-gemini-api-key"
DOCUMIND_GEMINI_MODEL = "gemini-3.8-flash"
```
Or export an environment variable:
```bash
export GOOGLE_API_KEY="your-google-gemini-api-key"
```

### Streamlit Community Cloud Deployment
1. Open your app's **Settings → Secrets** in Streamlit Community Cloud.
2. Paste the TOML snippet above (`GOOGLE_API_KEY = "..."`).
3. Save and reboot the app—DocuMind automatically detects `st.secrets["GOOGLE_API_KEY"]` and switches from Extractive Local Mode to Gemini API synthesis.
