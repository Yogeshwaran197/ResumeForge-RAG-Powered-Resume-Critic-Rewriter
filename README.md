# ResumeForge — RAG-Powered Resume Critic & Rewriter

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-purple)](https://langchain-ai.github.io/langgraph/)
[![LangChain](https://img.shields.io/badge/LangChain-1.8-1c9c7c)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-orange)](https://groq.com)
[![Cohere Rerank](https://img.shields.io/badge/Rerank-Cohere%20v4.0--pro-3959a9)](https://cohere.com)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-Chroma-ffcc00?logo=chromadb&logoColor=black)](https://www.trychroma.com)

**ResumeForge** is a CLI agent that reads your resume PDF, critiques it against retrieved resume-writing context, and iteratively rewrites it — looping *critic ⇄ rewriter* until the rewrite passes or 2 retries are exhausted. The whole workflow is a guarded **LangGraph** state machine with structured (JSON-schema) outputs at every node.

```
PDF resume → guardrail → query generator → hybrid retriever → critic ⇄ rewrite → final resume
```

---

## Table of Contents

- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Evaluation Results](#evaluation-results)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)

---

## Key Features

- **Input guardrail** — rejects non-resume / garbled input and treats resume content as *data only* (prompt-injection defense) before any other node runs.
- **Hybrid retrieval** — MMR vector search (70%) + BM25 lexical search (30%) ensemble, re-ranked with Cohere `rerank-v4.0-pro`, using local `BAAI/bge-m3` embeddings.
- **Self-critical loop** — a strict *critic* node lists weaknesses and names the broken rule; a *rewrite* node fixes them; the loop repeats until approval or **max 2 rewrite passes**.
- **Structured outputs everywhere** — every LLM call uses Pydantic models via `with_structured_output(..., method="json_schema")` (query generation is `strict=True`).
- **Hallucination guardrails in the rewrite prompt** — never invents facts/tools/numbers; missing metrics become `[add metric]` placeholders.
- **State persistence** — LangGraph `PostgresSaver` checkpointer, so every run is checkpointed and resumable by `thread_id`.
- **Observability** — LangSmith tracing enabled via environment variables.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> G{"guardrail<br/>valid resume?<treat as data>"}
    G -->|invalid / injected / empty| END([END])
    G -->|valid| Q["query_generator<br/>3–5 search queries<br/>(strict JSON schema)"]
    Q --> R["retriever<br/>MMR vector 0.7 + BM25 0.3<br/>→ Cohere rerank top-6"]
    R --> C["critic<br/>list weaknesses +<br/>the rule each breaks"]
    C --> W["rewrite<br/>fix weaknesses<br/>no invented facts"]
    W -->|rewrite_ok OR retry ≥ 2| END
    W -->|needs another pass| C
```

**Node outputs (structured schemas):**

| Node | Schema | Purpose |
|---|---|---|
| `guardrail` | `GuardrailResult{is_valid, reason}` | Accept/reject input |
| `query_generator` | `QueryList{queries: list[str]}` | 3–5 short search queries, one per weakness area |
| `retriever` | `guidelines: str` | Deduped chunks joined as review rules |
| `critic` | `CriticResult{weaknesses: list[str]}` | Approve or list rule violations |
| `rewrite` | `RewriteResult{resume, is_good_enough, feedback}` | Fixed resume + verdict + hand-off notes |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language / runtime | Python **3.13** |
| Package manager | **uv** (`uv.lock`) — `requirements.txt` also provided |
| Agent framework | **LangGraph** `StateGraph` + conditional edges |
| LLM | **Groq** — `openai/gpt-oss-120b` (JSON-schema structured outputs) |
| Embeddings | HuggingFace **`BAAI/bge-m3`** (local, via `sentence-transformers`) |
| Vector store | **ChromaDB** (persistent, collection `chroma_db`) |
| Keyword search | **BM25** (`rank_bm25`) |
| Retrieval fusion | `EnsembleRetriever` weights `[0.7, 0.3]` (vector / BM25) |
| Reranker | **Cohere** `rerank-v4.0-pro`, `top_n=6` |
| PDF parsing | `pypdf` via `PyPDFLoader` (chunks: 300 chars / 100 overlap) |
| Checkpointing | **PostgreSQL** via `psycopg 3` + `PostgresSaver` |
| Validation | Pydantic v2 (`json_schema` method) |
| Tracing | **LangSmith** (optional) |
| Interface | CLI (no web UI) |

---

## Project Structure

```
ResumeForge-RAG-Powered-Resume-Critic-Rewriter/
├── backend.py           # ⭐ Main entry point: LangGraph agent (5 nodes) + CLI runner
├── rag.py               # PDF loader → Chroma + BM25 + Cohere hybrid retriever
├── test.py              # Manual retrieval smoke script (see Known Limitations)
├── main.py              # uv init stub (unused)
├── pyproject.toml       # uv / PEP 621 manifest
├── requirements.txt     # pip-style dependencies
├── .env                 # Local secrets (git-ignored — never committed)
├── chroma.sqlite3       # Persistent Chroma index (committed)
└── <uuid>/              # Chroma collection segment data (committed)
```

---

## Setup

### Prerequisites

- **Python 3.13+** and [**uv**](https://docs.astral.sh/uv/) (or plain `pip`)
- **PostgreSQL** running locally (e.g. port `5432`) with a database, e.g. `resumeforge`
- API keys: **[Groq](https://console.groq.com)** and **[Cohere](https://dashboard.cohere.com)** (LangSmith optional)
- First run downloads `BAAI/bge-m3` from HuggingFace (~1–2 GB)

### 1. Clone

```bash
git clone https://github.com/Yogeshwaran197/ResumeForge-RAG-Powered-Resume-Critic-Rewriter.git
cd ResumeForge-RAG-Powered-Resume-Critic-Rewriter
```

### 2. Install dependencies

```bash
# Option A — uv (recommended, uses the lockfile)
uv sync

# Option B — pip
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment

Create a `.env` in the project root (git-ignored):

```env
GROQ_API_KEY=your_groq_api_key
COHERE_API_KEY=your_cohere_api_key
DATABASE_URL=postgresql://postgres:password@localhost:5432/resumeforge

# Optional — LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=ResumeForge
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

Create the database if it doesn't exist:

```bash
createdb resumeforge   # or: psql -c "CREATE DATABASE resumeforge;"
```

LangGraph checkpoint tables are created automatically on startup (`checkpointer.setup()`).

---

## Usage

```bash
# Windows PowerShell (recommended: force UTF-8 output)
$env:PYTHONIOENCODING='utf-8'
python backend.py

# Linux / macOS
python backend.py
```

You'll be prompted for the resume path:

```
Paste the path of your pdf : C:\path\to\your_resume.pdf
Length of the document : 1
Rewrite OK: True
Retries: 1
Feedback: Added explicit mention of ... ; ensured no invented data or metrics were introduced.

--- FINAL RESUME ---

<rewritten resume printed here>
```

> **Windows note:** set `PYTHONIOENCODING=utf-8` (as above). Resumes often contain
> non-ASCII characters (e.g. `‑`), which crash the default `cp1252` console codec
> **after** the agent has already finished.

> **Porting note:** `rag.py` currently hard-codes the Chroma persist directory as an
> absolute Windows path — change `persist_memory` in `rag.py:49` if your clone lives
> elsewhere (see [Known Limitations](#known-limitations)).

---

## Evaluation Results

> Evaluated **2026-12-01** on Windows 11 / Python 3.13.5 (CPU embeddings), Groq
> `openai/gpt-oss-120b`, Cohere `rerank-v4.0-pro`, local PostgreSQL.
> Each end-to-end run was executed with `python backend.py` and a real PDF.

### End-to-end agent runs

| # | Input PDF | Guardrail | `rewrite_ok` | Retries | Latency | Verdict |
|---|---|---|---|---|---|---|
| 1 | `Yogeshwaran_D_Resume.pdf` (1 page) | ✅ pass | ✅ `True` | 1 / 2 | **135.2 s** | ✅ Rewritten & approved |
| 2 | `Janarthan D-Resume.pdf` (2 pages) | ✅ pass | ✅ `True` | 1 / 2 | **86.2 s** | ✅ Rewritten & approved |
| 3 | `Study_Timetable.pdf` (non-resume, 632 chars) | ✅ **rejected → END** | `False` | **0** | 51.8 s | ✅ Correctly stopped before critic/rewrite |
| 4 | `Attention_is_all_you_need.pdf` (research paper) | ⚠️ API error | — | — | 142.2 s | ❌ Groq `413`: 22,901 tokens requested vs 8,000 TPM limit (input not truncated) |
| 5 | `Flight Boarding Pass.pdf` (image-only) | ⚠️ pre-guardrail crash | — | — | 29.6 s | ❌ 0 extractable text chunks → Chroma empty-embeddings `ValueError` |

**Summary metrics**

| Metric | Result |
|---|---|
| Valid-resume success rate | **2 / 2 (100 %)** — both produced an approved rewrite |
| Correct rejection of non-resume input | **1 / 1** (run 3: terminated at guardrail, 0 rewrite passes) |
| Avg. latency, successful runs | **110.7 s** (range 86.2 – 135.2 s) |
| Rewrite passes used | **1 of max 2** on both successful runs (no retry exhaustion) |
| Structured-output validation | All node outputs parsed via Pydantic JSON schema without fallback |
| Failure modes found | Oversized input (Groq TPM limit) · image-only PDF (0 chunks) · Windows `cp1252` print crash |

**Sample feedback produced by the agent**

- Run 1 — *"Added explicit mention of working in an agile team and contributing to production deployments reviewed by senior engineers; ensured no invented data or metrics were introduced."*
- Run 2 — *"Added the missing bullet points for continuous improvement, root-cause analysis, SAP order booking, and proposal efficiency. Removed duplicate entries and kept the original sections/layout. All guideline items are now present."*

### Retrieval sanity check (existing Chroma index)

| Query | Top hit | Warm latency |
|---|---|---|
| `production RAG deployment experience with reranking` | ✅ GenAI resume — "Hybrid Search (BM25 + vector), Cohere Reranking…" | 4,075 ms (cold) |
| `valve engineering RFQ proposal experience` | ✅ "Handle RFQs and technical proposals…" | 369 ms |
| `resume bullet missing quantified metrics impact` | ✅ "Optimized for repositories with 500+ commits…" | 262 ms |

- Index size after evaluation: **963 chunks** (see limitation #2 — the index grows on every run)
- **3 / 3 queries returned topically relevant top-5 results**; duplicates were observed in results (same chunk indexed repeatedly across runs)

---

## Known Limitations

1. **Hard-coded persist path** — `rag.py:49` pins the Chroma directory to an absolute Windows path; must be edited (or made configurable) to run on another machine.
2. **Index grows every run** — `Chroma.from_documents()` appends the input resume's chunks on each run with no dedup/reset (699 → 963 chunks during evaluation), which also produces duplicate retrieval results.
3. **Corpus is resumes, not rules** — the index contains resume PDFs (and an ATS template), while the prompts treat retrieved chunks as *resume-writing guidelines*. Retrieved "rules" are therefore mostly peer-resume/ATS-template text.
4. **No input truncation** — the full document text goes to the guardrail/LLM nodes, so large PDFs exceed Groq's token limits (observed: `413`, 22.9k > 8k TPM).
5. **Image-only PDFs crash before the guardrail** — 0 extractable text chunks cause a Chroma `ValueError` instead of a clean rejection.
6. **Windows console encoding** — printing non-ASCII feedback can raise `UnicodeEncodeError` (`cp1252`); use `PYTHONIOENCODING=utf-8`.
7. **`test.py` is broken** — `hybrid_search()` returns `(retriever, resume_text)`, but the script calls `.invoke()` on the tuple.
8. **No automated tests, CI, LICENSE, or web UI** — evaluation above was performed manually via CLI runs.

---

## Roadmap

- [ ] Make the Chroma persist path configurable (`RESUMEFORGE_INDEX_PATH` env var) and dedup the index
- [ ] Truncate/chunk long inputs before LLM calls; fail soft with a clear message on empty-text PDFs
- [ ] Replace or augment the corpus with a real resume-writing rules collection
- [ ] Fix `test.py` and add a proper `pytest` suite (guardrail, retrieval, node schemas)
- [ ] Add a lightweight web UI (Streamlit/FastAPI) for upload → critique → download
- [ ] Add a `LICENSE`

---

## Author

**Yogeshwaran D** — [github.com/Yogeshwaran197](https://github.com/Yogeshwaran197)
