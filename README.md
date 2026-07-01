# Enterprise AI Research Assistant

An advanced, agentic Retrieval-Augmented Generation (RAG) system designed to process, analyze, and synthesize insights from dense research papers and documents.

Built with **LangGraph** and **LangChain**, this assistant leverages multiple retrieval strategies (including a self-correcting agent loop) to tackle ambiguous queries, verify its own answers to prevent hallucinations, and provide accurate, inline source citations.

## ✨ Key Features

- **Multi-Agent Architecture**: Includes a **Planner** for intent classification, a **Writer** for grounded synthesis, and a strict **Critic** that evaluates answers out of 10 to ensure zero hallucination.
- **M5 Agentic Loop (LangGraph)**: An autonomous loop that evaluates if the current context is sufficient, reformulates the query if needed, and iteratively searches until the problem is solved.
- **Multi-Strategy Retrieval**: 
  - **Hybrid Search**: Combines Dense (FAISS) and Sparse (BM25) retrieval using Reciprocal Rank Fusion (RRF).
  - **Local Cross-Encoder Reranking**: Uses `BAAI/bge-reranker-base` to surface the most relevant chunks.
- **Fully Local & Private**: Configured out-of-the-box to use **LM Studio** and local HuggingFace embeddings (`sentence-transformers`), ensuring no sensitive data leaves your machine.
- **Modern Web Interface**: A sleek React + TypeScript + Vite frontend that streams thoughts and pipeline execution stages in real time.
- **FastAPI Backend**: Exposes the entire pipeline via REST and Server-Sent Events (SSE) for streaming capabilities.

---

## 🛠️ Technology Stack

- **Core Orchestration**: LangChain, LangGraph
- **Vector Store & Retrieval**: FAISS (Dense), Rank-BM25 (Sparse)
- **Backend**: Python 3, FastAPI, Uvicorn
- **Frontend**: React, TypeScript, Vite
- **Models**: LM Studio (LLM), Sentence-Transformers (Embeddings & Reranking)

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

## 🧠 Architecture Overview

When a query is submitted:
1. **Planner**: Evaluates the question and dynamically selects the best retrieval strategies (e.g., activating BM25 for keyword-heavy queries or Hyde for conceptual queries).
2. **Retrieval**: Fetches relevant context using FAISS/BM25 and reranks them. If the `Agentic` strategy is selected, a sub-agent loops to gather context until it is satisfied.
3. **Writer**: Drafts an answer using *only* the provided context, injecting `[Source N]` citations inline.
4. **Critic**: Evaluates the draft against the context. If it detects hallucinations or lack of detail, it rejects the draft and sends strict feedback back to the Writer for a redraft.

---

## 📄 License

This project is licensed under the MIT License.
