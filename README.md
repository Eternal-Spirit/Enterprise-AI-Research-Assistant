# Enterprise AI Research Assistant

An advanced, agentic Retrieval-Augmented Generation (RAG) system designed to process, analyze, and synthesize insights from dense research papers and documents.

Built with **LangGraph** and **LangChain**, this assistant leverages multiple retrieval strategies (including a self-correcting agent loop) to tackle ambiguous queries, verify its own answers to prevent hallucinations, and provide accurate, inline source citations.

## ✨ Key Features

- **Multi-Agent Architecture**: 3 specialized agents — **Planner** (intent classification & strategy selection), **Writer** (grounded synthesis with `[Source N]` citations), and **Critic** (multi-dimensional quality gate scoring 0–10) — orchestrated through a Writer→Critic feedback loop with configurable retry policy.
- **7 Retrieval Strategies (M0–M5 + Planner)**:
  - **Naive** (M0) — Plain FAISS dense similarity search (baseline).
  - **Hybrid** (M2) — Dense + BM25 sparse retrieval fused via Reciprocal Rank Fusion (RRF), then cross-encoder reranked.
  - **Contextual** (M3) — Anthropic-style contextual chunk enrichment before embedding (per-chunk LLM-generated situating blurbs).
  - **Decomposition** (M4) — LLM decomposes multi-hop questions into sub-queries, retrieves each independently, merges and reranks against the original.
  - **HyDE** (M4) — Hypothetical Document Embeddings — generates a plausible hypothetical answer and retrieves against that embedding instead of the question.
  - **Agentic** (M5) — LangGraph state machine: `retrieve → judge → reformulate → answer` with a 3-iteration safety cap.
  - **Planner** — Full Planner-driven multi-strategy routing that dynamically composes the optimal retrieval pipeline per query.
- **Automated Evaluation Pipeline**: Custom LLM-as-a-Judge benchmarking suite with a 10-question golden dataset, measuring **Faithfulness**, **Context Precision**, and **Answer Relevance** with per-query latency tracking and auto-generated markdown reports.
- **Two-Tier Caching Architecture**:
  - **L1**: In-memory exact-match response cache + LangChain SQLiteCache for LLM call deduplication.
  - **L2**: FAISS-backed **Semantic Cache** that catches paraphrased duplicate queries (cosine similarity ≥ 0.85 threshold), persisted to disk, reducing redundant LLM inference.
- **Local Cross-Encoder Reranking**: `BAAI/bge-reranker-base` via Sentence-Transformers — runs entirely on-device (CPU/GPU), no API calls.
- **Fully Local & Private**: Configured out-of-the-box for **LM Studio** with local HuggingFace embeddings (`nomic-embed-text-v1.5`). Also supports **OpenAI API** as an alternative provider.
- **Modern Web Interface**: React 19 + TypeScript + Vite 8 frontend with real-time SSE streaming of pipeline execution stages, markdown rendering, and a settings sidebar.
- **FastAPI Backend**: REST + SSE streaming endpoints, background PDF ingestion, dynamic settings reload via `.env`.

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| **Orchestration** | LangChain, LangGraph |
| **Agents** | Planner, Writer, Critic (each with independent model/temperature) |
| **Vector Store** | FAISS (`faiss-cpu`) |
| **Sparse Retrieval** | Rank-BM25 |
| **Fusion** | Reciprocal Rank Fusion (RRF) |
| **Reranking** | Sentence-Transformers CrossEncoder (`BAAI/bge-reranker-base`) |
| **Embeddings** | OpenAI-compatible via LM Studio (`nomic-embed-text-v1.5`) |
| **LLM** | LM Studio (local) or OpenAI API (dual-provider) |
| **Backend** | Python 3, FastAPI, Uvicorn |
| **Frontend** | React 19, TypeScript, Vite 8, Lucide Icons |
| **PDF Processing** | PyPDF |
| **Caching** | SQLiteCache (exact-match) + FAISS Semantic Cache (similarity) |
| **Resilience** | Tenacity (retry with exponential backoff) |
| **Evaluation** | Custom LLM-as-a-Judge (Faithfulness, Context Precision, Relevance) |

---

## 🚀 Getting Started

### Prerequisites
1. **Python 3.10+** installed.
2. **Node.js** (v18+) installed for the frontend.
3. **LM Studio** installed and running locally with an active model (default port 1234).

### 1. Backend Setup
Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/Eternal-Spirit/Enterprise-AI-Research-Assistant.git
cd Enterprise-AI-Research-Assistant

# Create a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Ingest Data
Place your PDF files into the `data/` directory, then run the ingestion pipeline to build the FAISS and BM25 indices:

```bash
python main.py ingest
```

### 3. Run the Backend Server
Start the FastAPI backend:

```bash
uvicorn api:app --reload
```
*The API will be available at `http://localhost:8000`*

### 4. Run the Frontend
Open a new terminal window and navigate to the frontend directory:

```bash
cd frontend
npm install
npm run dev
```
*The UI will be accessible at `http://localhost:5173`*

---

## 💻 CLI Usage

If you prefer the terminal, you can interact directly with the pipeline using `main.py`:

```bash
# Ask a question using the default Planner strategy
python main.py ask "What are the emerging agent architectures?"

# Force a specific strategy (e.g., agentic, hybrid, decomposition)
python main.py ask "Explain the multi-hop reasoning gap" --strategy agentic

# Compare answers across all strategies side-by-side
python main.py compare "What are the limitations of current LLM agents?"
```

---

## 📊 Benchmarking & Evaluation

Run the automated evaluation pipeline against the golden dataset:

```bash
# Evaluate using the Planner strategy (default)
python -m tests.benchmark

# Evaluate using a specific strategy
python -m tests.benchmark --strategy hybrid

# Limit to first N questions for quick tests
python -m tests.benchmark --questions 3 --output quick_report.md
```

The benchmark evaluates each query on:
- **Faithfulness** — Are all claims grounded in the retrieved context? (Hallucination detection)
- **Context Precision** — What fraction of retrieved chunks are actually relevant?
- **Answer Relevance** — Does the answer directly address the question?
- **Critic Score** — The pipeline's own internal quality gate (0–10)
- **Response Latency** — Wall-clock time per query

Results are output as a formatted `metrics_report.md`.

---

## 🧠 Architecture Overview

```
User Query
    │
    ▼
┌─────────────────┐
│   Semantic Cache │──→ HIT? Return instantly (cosine sim ≥ 0.85)
└────────┬────────┘
         │ MISS
         ▼
┌─────────────────┐
│     Planner     │──→ Classifies intent (factual/research/multi_hop/ambiguous)
│                 │    Selects strategy flags (BM25, HyDE, Decomposition, Rerank)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│              Retrieval Engine               │
│  ┌────────┐ ┌──────┐ ┌───────┐ ┌────────┐  │
│  │ Dense  │ │ BM25 │ │ HyDE  │ │ Decomp │  │
│  │ (FAISS)│ │      │ │       │ │        │  │
│  └───┬────┘ └──┬───┘ └──┬────┘ └───┬────┘  │
│      └────┬────┘        │          │        │
│           ▼             │          │        │
│     RRF Fusion ◄────────┘──────────┘        │
│           │                                 │
│           ▼                                 │
│   Cross-Encoder Rerank (BAAI/bge-reranker)  │
└────────────┬────────────────────────────────┘
             │
             ▼
┌─────────────────┐
│     Writer      │──→ Synthesizes grounded answer with [Source N] citations
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     Critic      │──→ Scores 0–10 on Completeness, Relevance, Grounding,
│                 │    Evidence Use, Hallucination Risk
└────────┬────────┘
         │
    Score ≥ 6? ──→ YES: Return answer
         │
         NO
         │
         ▼
    Writer.redraft() → Critic.evaluate() (up to 2 retries)
         │
         ▼
    Final Answer + Sources + Quality Metadata
```

---

## 📄 License

This project is licensed under the MIT License.
