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
from app.rag.vectorstore import invalidate_cache as invalidate_vectorstore_cache
from app.cache.semantic_cache import SemanticCache

# Initialize caching
set_llm_cache(SQLiteCache(database_path=str(settings.cache_dir / ".langchain.db")))

# Cache the pipeline singleton so Planner/Writer/Critic LLM clients
# are created ONCE and reused across all requests (not rebuilt per request).
_pipeline: ResearchPipeline | None = None
_response_cache: Dict[tuple, Any] = {}
_semantic_cache = SemanticCache()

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
    gemini_api_key: str
    llm_model: str
    embedding_model: str
    lm_studio_base_url: str
    llm_temperature: float
    planner_temperature: float
    writer_temperature: float
    critic_temperature: float
    dense_top_k: int
    bm25_top_k: int
    rerank_top_k: int
    chunk_size: int
    chunk_overlap: int
    rrf_k: int
    max_agent_iterations: int
    max_writer_retries: int
    critic_approval_threshold: int

# --- Endpoints ---

@app.post("/api/ask")
def ask_question(req: AskRequest):
    try:
        # L1: exact-match in-memory cache
        cache_key = (req.question, req.strategy, req.top_k, settings.llm_provider, settings.llm_model)
        if cache_key in _response_cache:
            return _response_cache[cache_key]

        # L2: semantic similarity cache
        sem_hit = _semantic_cache.lookup(req.question, strategy=req.strategy)
        if sem_hit is not None:
            _response_cache[cache_key] = sem_hit  # promote to L1
            return sem_hit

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
        if "An error occurred" not in response.get("answer", ""):
            _response_cache[cache_key] = response
            _semantic_cache.store(req.question, strategy=req.strategy, response=response)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ask/stream")
async def ask_question_stream(req: AskRequest):
    """SSE endpoint that streams pipeline stage updates to the frontend."""

    cache_key = (req.question, req.strategy, req.top_k, settings.llm_provider, settings.llm_model)
    if cache_key in _response_cache:
        # L1 exact-match hit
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

    # L2: semantic similarity cache
    sem_hit = _semantic_cache.lookup(req.question, strategy=req.strategy)
    if sem_hit is not None:
        _response_cache[cache_key] = sem_hit  # promote to L1

        def sem_cached_event_generator():
            yield f"data: {json.dumps({'stage': 'status', 'message': 'Returning semantically cached result...'})}\n\n"
            sem_response = {**sem_hit, "stage": "done"}
            yield f"data: {json.dumps(sem_response)}\n\n"

        return StreamingResponse(
            sem_cached_event_generator(),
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
            import uuid
            import logging
            from app.models.llm import get_llm
            logger = logging.getLogger("api")
            
            req_id = str(uuid.uuid4())[:8]
            dummy_llm = get_llm()
            
            logger.info(
                f"\n--- REQUEST START ---\n"
                f"Request ID: {req_id}\n"
                f"Selected Provider: {settings.llm_provider}\n"
                f"Selected Model: {settings.llm_model}\n"
                f"Embedding Provider: {'lm_studio' if 'nomic' in settings.embedding_model else settings.llm_provider}\n"
                f"Embedding Model: {settings.embedding_model}\n"
                f"LLM Client Type: {type(dummy_llm.client).__name__}\n"
                f"---------------------"
            )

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
            if "An error occurred" not in response.get("answer", ""):
                _response_cache[cache_key] = response
                _semantic_cache.store(req.question, strategy=req.strategy, response=response)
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
    raw_openai = settings.openai_api_key
    masked_openai = f"sk-...{raw_openai[-4:]}" if raw_openai and len(raw_openai) > 4 else ("" if not raw_openai else "sk-...****")

    raw_gemini = settings.gemini_api_key
    masked_gemini = f"AIza...{raw_gemini[-4:]}" if raw_gemini and len(raw_gemini) > 4 else ("" if not raw_gemini else "AIza...****")

    return {
        "llm_provider": settings.llm_provider,
        "openai_api_key": masked_openai,
        "gemini_api_key": masked_gemini,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "lm_studio_base_url": settings.lm_studio_base_url,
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
        "gemini_api_key": "GEMINI_API_KEY",
        "llm_model": "LLM_MODEL",
        "embedding_model": "EMBEDDING_MODEL",
        "lm_studio_base_url": "LM_STUDIO_BASE_URL",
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
        
        # Security: Do not overwrite the API keys if they are masked or empty
        if key == "openai_api_key":
            if not val or val.startswith("sk-..."):
                continue
        elif key == "gemini_api_key":
            if not val or val.startswith("AIza..."):
                continue
                
        dotenv.set_key(env_file, env_key, str(val))
    
    # Dynamically reload settings in memory
    settings.reload()
    
    # Reset singletons so they pick up the new models and providers
    global _pipeline, _semantic_cache
    _pipeline = None
    # SemanticCache maintains a persisted FAISS index and entries list in memory.
    # To reload the embeddings without losing the in-memory cache, we just clear its initialization flag.
    # The next lookup/store will rebuild self._embeddings using the new settings.
    _semantic_cache._initialized = False
    _semantic_cache._embeddings = None
    
    # Invalidate the FAISS document vectorstore cache as well
    invalidate_vectorstore_cache()
    
    return {"status": "success", "message": "Settings updated and reloaded successfully."}






