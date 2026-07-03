from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import shutil
import json
import threading
import queue
from pathlib import Path
from typing import Optional, List, Dict, Any
import dotenv

from app.config import settings
from app.pipeline.research_pipeline import ResearchPipeline
from app.rag.retrieve import Strategy
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from app.rag.ingest import run_ingest

# Initialize caching
set_llm_cache(SQLiteCache(database_path=str(settings.cache_dir / ".langchain.db")))

# Cache the pipeline singleton so Planner/Writer/Critic LLM clients
# are created ONCE and reused across all requests (not rebuilt per request).
_pipeline: ResearchPipeline | None = None
_response_cache: Dict[tuple, Any] = {}

def get_pipeline() -> ResearchPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ResearchPipeline()
    return _pipeline

app = FastAPI(title="Research Assistant API")

# Allow frontend to communicate with API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Models ---

class AskRequest(BaseModel):
    question: str
    strategy: str = "planner"
    top_k: Optional[int] = None

class SettingsUpdate(BaseModel):
    llm_provider: str
    openai_api_key: str
    llm_temperature: float
    planner_temperature: float
    writer_temperature: float
    critic_temperature: float
    dense_top_k: int
    bm25_top_k: int
    rerank_top_k: int
    chunk_size: int
    chunk_overlap: int

# --- Endpoints ---

@app.post("/api/ask")
def ask_question(req: AskRequest):
    try:
        cache_key = (req.question, req.strategy, req.top_k)
        if cache_key in _response_cache:
            return _response_cache[cache_key]

        pipeline = get_pipeline()
        strategy_enum = Strategy(req.strategy)
        
        result = pipeline.run(
            question=req.question,
            strategy=strategy_enum,
            top_k=req.top_k,
        )
        
        # Serialize response
        response = {
            "question": result.question,
            "answer": result.answer,
            "strategy": result.strategy.value,
            "sources": [
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page"),
                    "rerank_score": doc.metadata.get("rerank_score"),
                    "content": doc.page_content,
                }
                for doc in result.source_documents
            ],
            "critic_score": result.critic_score,
            "critic_approved": result.critic_approved,
            "writer_confidence": result.writer_confidence,
            "plan": result.plan.to_dict() if result.plan else None,
        }
        _response_cache[cache_key] = response
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ask/stream")
async def ask_question_stream(req: AskRequest):
    """SSE endpoint that streams pipeline stage updates to the frontend."""

    cache_key = (req.question, req.strategy, req.top_k)
    if cache_key in _response_cache:
        # Return instantly using the cache
        def cached_event_generator():
            yield f"data: {json.dumps({'stage': 'status', 'message': 'Returning cached result...'})}\n\n"
            yield f"data: {json.dumps(_response_cache[cache_key])}\n\n"

        return StreamingResponse(
            cached_event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    status_queue: queue.Queue = queue.Queue()

    def on_status(stage: str, message: str) -> None:
        status_queue.put({"stage": stage, "message": message})
        
    def on_token(chunk: str) -> None:
        status_queue.put({"stage": "writing_chunk", "chunk": chunk})
        
    def on_clear() -> None:
        status_queue.put({"stage": "writing_clear"})

    def run_pipeline() -> None:
        try:
            pipeline = get_pipeline()
            strategy_enum = Strategy(req.strategy)
            result = pipeline.run(
                question=req.question,
                strategy=strategy_enum,
                top_k=req.top_k,
                on_status=on_status,
                on_token=on_token,
                on_clear=on_clear,
            )
            # Put the final result into the queue
            response = {
                "stage": "done",
                "question": result.question,
                "answer": result.answer,
                "strategy": result.strategy.value,
                "sources": [
                    {
                        "source": doc.metadata.get("source", "unknown"),
                        "page": doc.metadata.get("page"),
                        "rerank_score": doc.metadata.get("rerank_score"),
                        "content": doc.page_content,
                    }
                    for doc in result.source_documents
                ],
                "critic_score": result.critic_score,
                "critic_approved": result.critic_approved,
                "writer_confidence": result.writer_confidence,
                "plan": result.plan.to_dict() if result.plan else None,
            }
            _response_cache[cache_key] = response
            status_queue.put(response)
        except Exception as e:
            status_queue.put({"stage": "error", "message": str(e)})

    # Run the pipeline in a background thread so we can stream status updates
    thread = threading.Thread(target=run_pipeline, daemon=True)
    thread.start()

    def event_generator():
        while True:
            try:
                event = status_queue.get(timeout=15)  # 15s timeout for keepalive
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("stage") in ("done", "error"):
                    break
            except queue.Empty:
                # Timeout — send an SSE comment as a keepalive and continue waiting
                yield ": keepalive\n\n"
                continue

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/upload")
async def upload_pdf(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...) ):
    settings.ensure_dirs()
    uploaded_names = []
    skipped_names = []

    for file in files:
        if not file.filename.endswith(".pdf"):
            continue

        file_path = settings.data_dir / file.filename

        if file_path.exists():
            skipped_names.append(file.filename)
            continue

        # Save the file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        uploaded_names.append(file.filename)

    if uploaded_names:
        # Trigger background ingestion only if new files were uploaded
        background_tasks.add_task(run_ingest, contextual=False)

    msg = f"Uploaded: {len(uploaded_names)}. Skipped (exists): {len(skipped_names)}."
    return {"status": "success", "message": msg, "uploaded": uploaded_names, "skipped": skipped_names}


@app.get("/api/settings")
async def get_settings():
    raw_key = settings.openai_api_key
    masked_key = f"sk-...{raw_key[-4:]}" if raw_key and len(raw_key) > 4 else ("" if not raw_key else "sk-...****")

    return {
        "llm_provider": settings.llm_provider,
        "openai_api_key": masked_key,
        "llm_temperature": settings.llm_temperature,
        "planner_temperature": settings.planner_temperature,
        "writer_temperature": settings.writer_temperature,
        "critic_temperature": settings.critic_temperature,
        "dense_top_k": settings.dense_top_k,
        "bm25_top_k": settings.bm25_top_k,
        "rerank_top_k": settings.rerank_top_k,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "rrf_k": settings.rrf_k,
        "max_agent_iterations": settings.max_agent_iterations,
        "max_writer_retries": settings.max_writer_retries,
        "critic_approval_threshold": settings.critic_approval_threshold
    }

@app.post("/api/settings")
async def update_settings(new_settings: SettingsUpdate):
    # Save to .env file
    env_file = ".env"
    
    # Map pydantic fields to .env keys
    mapping = {
        "llm_provider": "LLM_PROVIDER",
        "openai_api_key": "OPENAI_API_KEY",
        "llm_temperature": "LLM_TEMPERATURE",
        "planner_temperature": "PLANNER_TEMPERATURE",
        "writer_temperature": "WRITER_TEMPERATURE",
        "critic_temperature": "CRITIC_TEMPERATURE",
        "dense_top_k": "DENSE_TOP_K",
        "bm25_top_k": "BM25_TOP_K",
        "rerank_top_k": "RERANK_TOP_K",
        "chunk_size": "CHUNK_SIZE",
        "chunk_overlap": "CHUNK_OVERLAP",
        "rrf_k": "RRF_K",
        "max_agent_iterations": "MAX_AGENT_ITERATIONS",
        "max_writer_retries": "MAX_WRITER_RETRIES",
        "critic_approval_threshold": "CRITIC_APPROVAL_THRESHOLD"
    }
    
    for key, env_key in mapping.items():
        val = getattr(new_settings, key)
        
        # Security: Do not overwrite the API key if it's masked or empty
        if key == "openai_api_key":
            if not val or val.startswith("sk-..."):
                continue
                
        dotenv.set_key(env_file, env_key, str(val))
    
    # Dynamically reload settings in memory
    settings.reload()
    
    return {"status": "success", "message": "Settings updated and reloaded successfully."}
