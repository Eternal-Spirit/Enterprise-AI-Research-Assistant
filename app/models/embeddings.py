"""
app/models/embeddings.py

Embedding client backed by LM Studio's OpenAI-compatible /v1/embeddings
endpoint (the local equivalent of the reference project's
HuggingFaceEmbedding(BAAI/bge-small-en-v1.5) — except here the embedding
model itself also runs inside LM Studio, not via a separate HF download).
Used identically at ingest time (embedding chunks/contextualized chunks)
and at query time (embedding the user's query for dense search).
"""

from __future__ import annotations

import logging

from langchain_openai import OpenAIEmbeddings

from app.config import settings

logger = logging.getLogger(__name__)


def get_embeddings() -> OpenAIEmbeddings:
    """
    Returns a LangChain-compatible embeddings object.
    
    If using LM Studio, chunk_size=1 is required.
    If using OpenAI API, chunk_size=1000 is used for massive performance gains.
    """
    provider = settings.llm_provider.lower()
    model_name = settings.embedding_model.lower()
    
    if provider == "openai" and not (model_name.startswith("gemini") or model_name.startswith("models/")):
        logger.debug("Initializing embeddings for OpenAI API: model=%s", settings.embedding_model)
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            chunk_size=1000,
        )
        
    if model_name.startswith("gemini") or model_name.startswith("models/"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        logger.debug("Initializing embeddings for Gemini API: model=%s", settings.embedding_model)
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.gemini_api_key,
        )
    
    # LM Studio default
    logger.debug(
        "Initializing embeddings for LM Studio: model=%s base_url=%s",
        settings.embedding_model,
        settings.lm_studio_base_url,
    )
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.lm_studio_base_url,
        api_key=settings.lm_studio_api_key,
        chunk_size=1,
        check_embedding_ctx_length=False,
    )
