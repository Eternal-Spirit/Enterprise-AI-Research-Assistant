"""
app/config.py

Single source of truth for configuration — mirrors the role `common.py`
plays in the reference project, but stripped of OpenRouter/RAGAS/goldset
concerns. Everything else (ingest, strategies, reranker, LLM wrapper)
imports `settings` from here instead of touching os.environ directly,
which keeps LM Studio enforced as the one and only model provider in a
single place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, MISSING
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    return int(val) if val else default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    return float(val) if val else default


def _get_default_llm_model(provider: str) -> str:
    provider = provider.lower()
    if provider == "gemini":
        return "gemini-3.6-flash"
    elif provider == "openai":
        return "gpt-4o"
    return "qwen/qwen3.5-9b"


@dataclass
class Settings:
    # --- Providers ---
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "lm_studio").lower()
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )

    # --- LM Studio ---
    lm_studio_base_url: str = field(
        default_factory=lambda: os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    )
    lm_studio_api_key: str = field(
        default_factory=lambda: os.getenv("LM_STUDIO_API_KEY", "lm-studio")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL") or _get_default_llm_model(os.getenv("LLM_PROVIDER", "lm_studio"))
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small" if os.getenv("LLM_PROVIDER", "").lower() == "openai" else "text-embedding-nomic-embed-text-v1.5")
    )

    # --- Per-role model overrides (all fall back to llm_model if unset) ---
    # Set PLANNER_MODEL / WRITER_MODEL / CRITIC_MODEL to route each agent
    # to a different LM Studio model slot (e.g. a faster model for planning).
    planner_model: str = field(
        default_factory=lambda: os.getenv("PLANNER_MODEL") or os.getenv("LLM_MODEL", "qwen/qwen3.5-9b")
    )
    writer_model: str = field(
        default_factory=lambda: os.getenv("WRITER_MODEL") or os.getenv("LLM_MODEL", "qwen/qwen3.5-9b")
    )
    critic_model: str = field(
        default_factory=lambda: os.getenv("CRITIC_MODEL") or os.getenv("LLM_MODEL", "qwen/qwen3.5-9b")
    )

    # --- Reranker (local, sentence-transformers, no API) ---
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    )
    reranker_device: str = field(
        default_factory=lambda: os.getenv("RERANKER_DEVICE", "cpu")
    )
    reranker_max_length: int = field(
        default_factory=lambda: _env_int("RERANKER_MAX_LENGTH", 512)
    )

    # --- Paths ---
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "./data")))
    vectorstore_dir: Path = field(default_factory=lambda: Path(os.getenv("VECTORSTORE_DIR", "./vectorstore")))
    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("CACHE_DIR", "./cache")))

    # --- Chunking ---
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))

    # --- Retrieval (M2) ---
    dense_top_k: int = field(default_factory=lambda: _env_int("DENSE_TOP_K", 20))
    bm25_top_k: int = field(default_factory=lambda: _env_int("BM25_TOP_K", 20))
    rerank_top_k: int = field(default_factory=lambda: _env_int("RERANK_TOP_K", 5))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))

    # --- M5 agentic loop ---
    max_agent_iterations: int = field(default_factory=lambda: _env_int("MAX_AGENT_ITERATIONS", 3))

    # --- Semantic cache ---
    semantic_cache_threshold: float = field(
        default_factory=lambda: _env_float("SEMANTIC_CACHE_THRESHOLD", 0.85)
    )

    # --- LLM generation ---
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.3))

    # --- Per-role temperatures ---
    # Planner and Critic use 0.0 (deterministic classification / evaluation).
    # Writer uses 0.2 (structured but allows slight paraphrase variation).
    planner_temperature: float = field(default_factory=lambda: _env_float("PLANNER_TEMPERATURE", 0.0))
    writer_temperature: float = field(default_factory=lambda: _env_float("WRITER_TEMPERATURE", 0.2))
    critic_temperature: float = field(default_factory=lambda: _env_float("CRITIC_TEMPERATURE", 0.0))

    # --- Writer → Critic agentic feedback loop ---
    # max_writer_retries: how many times the Writer may redraft after a Critic rejection.
    # critic_approval_threshold: minimum score (0–10) the Critic must give to approve.
    max_writer_retries: int = field(default_factory=lambda: _env_int("MAX_WRITER_RETRIES", 2))
    critic_approval_threshold: int = field(default_factory=lambda: _env_int("CRITIC_APPROVAL_THRESHOLD", 6))

    @property
    def bm25_index_path(self) -> Path:
        return self.cache_dir / "bm25.pkl"

    @property
    def contextual_chunks_path(self) -> Path:
        return self.cache_dir / "contextual_chunks.json"

    @property
    def semantic_cache_dir(self) -> Path:
        return self.cache_dir / "semantic_cache"

    @property
    def metadata_path(self) -> Path:
        return self.cache_dir / "metadata.json"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.vectorstore_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)

    def reload(self) -> None:
        """Reload all configuration from the .env file dynamically."""
        load_dotenv(override=True)
        for f in fields(self):
            if f.default_factory is not MISSING:
                setattr(self, f.name, f.default_factory())


settings = Settings()
